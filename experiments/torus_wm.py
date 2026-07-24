"""Phase 2+: K-dimensional intrinsic manifolds with a rank-K learned frame section.

Generalizes the S^1 walk world model (rank-1 tangent, scalar action) to a
K-knob action space walking along an oriented tangent K-FRAME:

    Q(z)          top-K tangent directions from the memory covariance (stop-grad,
                  low-rank SVD -- the rank-K analog of wm_s1's P = q q^T)
    e_i = Q Q^T g_i(z)          section g emits K raw fields, each projected into
                                the tangent space -> an ORIENTED K-frame [e_1..e_K]
    z' = Ret(z + sum_i c_i e_i),   c = a(u),  u in R^K

``a`` depends on the action ALONE. A fixed u->c map can only reproduce motion
everywhere if the frame never rotates/reflects as you move over the manifold, so
a globally coherent frame is FORCED -- the same emergence argument as phase 1,
now for a K-frame. A soft frame loss (|e_i|~1, e_i . e_j ~ 0) keeps it a good
basis without a hard Gram-Schmidt.

Manifolds (all at LATENT_DIM=128):
  torus K=2,3,4   flat T^K (Clifford embedding in R^2K). PARALLELIZABLE for every
                  K -> a global K-frame exists, so frame coherence + commuting
                  knobs SHOULD hold and scale with K.
  sphere (K=2)    S^2: curved, NOT parallelizable (hairy-ball). No global frame
                  exists -> plane_align may fit locally but orientation coherence
                  SHOULD stay low. Topology probe: the mechanism ought to expose
                  the obstruction rather than paper over it.

Outputs -> logs/<ts>_torus_wm/.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn, Tensor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from runs import run_dir, save_json

# See wm_s1.py: CUDA -> float32 (fp64 is ~1/64 on consumer GPUs), CPU -> float64.
# Environments generate float64 on CPU; cast to (DEVICE, DTYPE) at the model
# boundary. Override with MHF_DEVICE=cpu|cuda.
DEVICE = torch.device(os.environ.get(
    "MHF_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
DTYPE = torch.float32 if DEVICE.type == "cuda" else torch.float64

SEED = 0
OBS_DIM = 16
LATENT_DIM = 128
N_TRAJ = 10000
H_TRAIN = 4
BATCH = 256
STEPS = 8000
WARMUP = 1000
RAMP = 3000
LR = 1e-3
ACTION_MAX = 0.5           # per knob
NOISE = 0.01
# (kind, K, n_slots): slot count grows with intrinsic volume to tile T^K
RUNS = (("torus", 2, 196), ("torus", 3, 512), ("torus", 4, 900),
        ("sphere", 2, 196))


class ManifoldEnv:
    """obs = W @ r(state) + noise. State is K angles; torus wraps every angle,
    sphere (K=2) reflects the polar angle at the poles (azimuth flips by pi)."""

    def __init__(self, kind: str, K: int, seed: int = 0):
        self.kind, self.K = kind, K
        g = torch.Generator().manual_seed(seed)
        m = 2 * K if kind == "torus" else 3
        self.W = torch.randn(OBS_DIM, m, generator=g, dtype=torch.float64) / np.sqrt(m)
        self._noise_g = torch.Generator().manual_seed(seed + 1)

    def coords(self, ang: Tensor) -> Tensor:              # (B, K) -> (B, m)
        if self.kind == "torus":
            return torch.cat([torch.cos(ang), torch.sin(ang)], dim=1)
        th, ph = ang[:, 0], ang[:, 1]                     # polar, azimuth
        s = torch.sin(th)
        return torch.stack([s * torch.cos(ph), s * torch.sin(ph), torch.cos(th)], 1)

    def sample_state(self, n: int, g) -> Tensor:
        if self.kind == "torus":
            return 2 * np.pi * torch.rand(n, self.K, generator=g, dtype=torch.float64)
        th = torch.acos(2 * torch.rand(n, generator=g, dtype=torch.float64) - 1)
        ph = 2 * np.pi * torch.rand(n, generator=g, dtype=torch.float64)
        return torch.stack([th, ph], dim=1)

    def step_state(self, ang: Tensor, u: Tensor) -> Tensor:
        if self.kind == "torus":
            return (ang + u) % (2 * np.pi)
        th = ang[:, 0] + u[:, 0]
        ph = ang[:, 1] + u[:, 1]
        over = th > np.pi;  th = torch.where(over, 2 * np.pi - th, th)
        ph = torch.where(over, ph + np.pi, ph)
        under = th < 0;     th = torch.where(under, -th, th)
        ph = torch.where(under, ph + np.pi, ph)
        return torch.stack([th.clamp(1e-4, np.pi - 1e-4), ph % (2 * np.pi)], dim=1)

    def obs(self, ang: Tensor, noise: bool = True) -> Tensor:
        o = self.coords(ang) @ self.W.T
        if noise:
            o = o + NOISE * torch.randn(o.shape, generator=self._noise_g,
                                        dtype=torch.float64)
        return o

    def sample_trajectories(self, n: int, H: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        ang = self.sample_state(n, g)
        us = ACTION_MAX * (2 * torch.rand(n, H, self.K, generator=g,
                                          dtype=torch.float64) - 1)
        obs = [self.obs(ang)]
        for h in range(H):
            ang = self.step_state(ang, us[:, h])
            obs.append(self.obs(ang))
        return torch.stack(obs, dim=1), us


# ── model ─────────────────────────────────────────────────────────────────────
def mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for x, y in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(x, y), nn.SiLU()]
    return nn.Sequential(*layers[:-1]).to(DTYPE)


class Memory(nn.Module):
    def __init__(self, n_slots: int, dim: int, beta0: float = 20.0):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(n_slots, dim, dtype=DTYPE))
        self.log_beta = nn.Parameter(torch.tensor(np.log(beta0), dtype=DTYPE))

    @property
    def beta(self) -> Tensor:
        return self.log_beta.exp()

    def attention(self, z: Tensor) -> Tensor:
        return torch.softmax(-0.5 * self.beta * torch.cdist(z, self.slots) ** 2, dim=1)

    def retract(self, z: Tensor) -> Tensor:
        return self.attention(z) @ self.slots

    def tangent_frame(self, z: Tensor, k: int, iters: int = 20) -> Tensor:
        """Stop-grad orthonormal top-k tangent basis Q (B, dim, k) of the
        attention-weighted, centered slot cloud.

        Top-k right singular subspace of ``Y = sqrt(p) (xi - mu)`` == top-k
        eigenspace of ``C = Y^T Y``, computed by orthogonal (subspace) iteration:
        pure batched matmul + a tiny (dim x k) QR per step. Much faster than a
        batched ``svd`` on GPU and free of its fp32 convergence failures on
        near-degenerate clouds early in training."""
        with torch.no_grad():
            p = self.attention(z)
            X = self.slots[None] - (p @ self.slots)[:, None, :]
            Y = p.clamp_min(0).sqrt()[:, :, None] * X            # (B, M, dim)
            C = Y.transpose(1, 2) @ Y                            # (B, dim, dim)
            V, _ = torch.linalg.qr(C[:, :, :k])                  # (B, dim, k) init
            for _ in range(iters):
                V, _ = torch.linalg.qr(C @ V)
            return V                                             # (B, dim, k)


class TorusWM(nn.Module):
    def __init__(self, K: int, n_slots: int):
        super().__init__()
        self.K = K
        self.enc = mlp([OBS_DIM, 128, 128, LATENT_DIM])
        self.dec = mlp([LATENT_DIM, 128, 128, OBS_DIM])
        self.mem = Memory(n_slots, LATENT_DIM)
        self.section = mlp([LATENT_DIM, 128, 128, K * LATENT_DIM])   # g_1..g_K
        self.dist = mlp([K, 64, 64, K])                             # a(u) -> c

    def frame(self, z: Tensor) -> Tensor:                 # (B, K, D)
        Q = self.mem.tangent_frame(z, self.K)             # (B, D, K) stop-grad
        g = self.section(z).view(z.shape[0], self.K, -1)  # (B, K, D)
        c = torch.einsum("bdk,bnd->bnk", Q, g)            # (B, K, k)
        return torch.einsum("bdk,bnk->bnd", Q, c)         # (B, K, D)  projected

    def step(self, z: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        e = self.frame(z)                                 # (B, K, D)
        c = self.dist(u)                                  # (B, K) state-independent
        delta = torch.einsum("bn,bnd->bd", c, e)
        z_next = self.mem.retract(z + delta)
        norms = e.norm(dim=2)                             # (B, K)
        gram = torch.einsum("bnd,bmd->bnm", e, e)         # (B, K, K)
        eye = torch.eye(self.K, dtype=e.dtype, device=e.device)
        off = (gram * (1 - eye)) ** 2
        frame_pen = ((norms - 1) ** 2).sum(1) + 0.5 * off.sum((1, 2))
        return z_next, frame_pen


# ── training ──────────────────────────────────────────────────────────────────
def train(env: ManifoldEnv, n_slots: int, data, log_every: int = 1000):
    o_seq, us = data
    o_seq, us = o_seq.to(DEVICE, DTYPE), us.to(DEVICE, DTYPE)
    H = us.shape[1]
    torch.manual_seed(SEED)
    model = TorusWM(env.K, n_slots).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(SEED + 7)
    n = o_seq.shape[0]
    for step in range(STEPS):
        idx = torch.randint(0, n, (BATCH,), generator=g).to(DEVICE)
        ob, ub = o_seq[idx], us[idx]
        z = model.enc(ob[:, 0])
        recon = ((model.dec(z) - ob[:, 0]) ** 2).mean()
        anchor = ((model.mem.retract(z.detach()) - z.detach()) ** 2).mean()
        loss = recon + anchor
        pred = latent = torch.zeros((), device=DEVICE, dtype=DTYPE)
        if step >= WARMUP:
            Hc = 1 if step < RAMP else H
            frame_acc = torch.zeros((), device=DEVICE, dtype=DTYPE)
            for h in range(Hc):
                z, fpen = model.step(z, ub[:, h])
                pred = pred + ((model.dec(z) - ob[:, h + 1]) ** 2).mean()
                latent = latent + ((z - model.enc(ob[:, h + 1]).detach()) ** 2).mean()
                frame_acc = frame_acc + fpen.mean()
            pred, latent = pred / Hc, latent / Hc
            loss = loss + pred + latent + 0.1 * frame_acc / Hc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == STEPS - 1:
            print(f"  [{env.kind} K={env.K}] step {step:>5}  recon {float(recon):.2e}"
                  f"  pred {float(pred):.2e}  latent {float(latent):.2e}"
                  f"  anchor {float(anchor):.2e}")
    return model


# ── evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def cycle_winding(model, env, knob: int, base: Tensor) -> float:
    t = torch.linspace(0, 2 * np.pi, 200, dtype=torch.float64)[:-1]
    ang = base.repeat(len(t), 1)
    if env.kind == "sphere" and knob == 0:                # polar: sweep interior
        ang[:, 0] = torch.linspace(0.15, np.pi - 0.15, len(t))
    else:
        ang[:, knob] = t
    Z = model.enc(env.obs(ang, noise=False).to(DEVICE, DTYPE))
    Zc = Z - Z.mean(0)
    _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
    xy = (Zc @ Vh[:2].T).cpu().numpy()
    a = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    return float((a[-1] - a[0]) / (2 * np.pi))


@torch.no_grad()
def evaluate(model: TorusWM, env: ManifoldEnv) -> tuple[dict, Tensor]:
    md = lambda x: x.to(DEVICE, DTYPE)                    # cast env tensors to model
    K = env.K
    g = torch.Generator().manual_seed(7)
    M = 1500
    ang = env.sample_state(M, g)
    Z0 = model.enc(md(env.obs(ang, noise=False)))
    scale = float((Z0 - Z0.mean(0)).norm(dim=1).mean())

    # true tangent frame via finite differences along each knob (K-general)
    eps = 1e-3
    T = []
    for i in range(K):
        du = torch.zeros_like(ang); du[:, i] = eps
        zp = model.enc(md(env.obs(env.step_state(ang, du), noise=False)))
        zm = model.enc(md(env.obs(env.step_state(ang, -du), noise=False)))
        T.append((zp - zm) / (2 * eps))
    T = torch.stack(T, dim=1)                             # (M, K, D)
    E = model.frame(Z0)                                   # (M, K, D)

    def orthobasis(F):                                    # (M,K,D) -> (M,D,K) orthonormal
        Q, _ = torch.linalg.qr(F.transpose(1, 2))
        return Q
    Qe, Qt = orthobasis(E), orthobasis(T)
    O = torch.einsum("mdk,mdl->mkl", Qe, Qt)              # (M, K, K) overlap
    sv = torch.linalg.svdvals(O)                          # cos principal angles
    plane_align = float(sv.mean())                        # ~1 => E spans true tangent space
    dets = torch.linalg.det(O)
    orient_consistency = float(max((dets > 0).double().mean(),
                                   (dets < 0).double().mean()))
    # frame constancy: is the frame->truth map O(z) the SAME matrix everywhere?
    Ov = O.reshape(M, -1)
    Om = Ov.mean(0, keepdim=True)
    const_align = float(torch.cosine_similarity(Ov, Om.expand_as(Ov), dim=1).mean())

    # commutativity of knobs 0 and 1: (u0) then (u1) vs (u1) then (u0)
    g2 = torch.Generator().manual_seed(321)
    mm = 256
    zc = model.enc(md(env.obs(env.sample_state(mm, g2), noise=False)))
    u0 = torch.zeros(mm, K, device=DEVICE, dtype=DTYPE); u0[:, 0] = ACTION_MAX * 0.6
    u1 = torch.zeros(mm, K, device=DEVICE, dtype=DTYPE); u1[:, 1] = ACTION_MAX * 0.6
    p01 = model.step(model.step(zc, u0)[0], u1)[0]
    p10 = model.step(model.step(zc, u1)[0], u0)[0]
    commute = float((p01 - p10).norm(dim=1).mean()) / max(scale, 1e-9)

    # open-loop rollout error (obs, relative)
    g3 = torch.Generator().manual_seed(123)
    mr, Hr = 100, 20
    ar = env.sample_state(mr, g3)
    us = ACTION_MAX * (2 * torch.rand(Hr, mr, K, generator=g3, dtype=torch.float64) - 1)
    z = model.enc(md(env.obs(ar, noise=False)))
    o_scale = float(env.obs(ar, noise=False).norm(dim=1).mean())
    for h in range(Hr):
        z = model.step(z, md(us[h]))[0]
        ar = env.step_state(ar, us[h])
    roll = float((model.dec(z) - md(env.obs(ar, noise=False))).norm(dim=1).mean()) / o_scale

    base = env.sample_state(1, torch.Generator().manual_seed(5))[0]
    windings = [round(cycle_winding(model, env, i, base), 3) for i in range(K)]

    return {
        "frame_plane_align": round(plane_align, 4),
        "frame_orient_consistency": round(orient_consistency, 4),
        "frame_const_align": round(const_align, 4),
        "cycle_windings": windings,
        "commutativity_err_rel": round(commute, 4),
        "rollout_obs_rel@20": round(roll, 4),
        "learned_beta": round(float(model.mem.beta), 3),
    }, Z0


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir = run_dir("torus_wm")
    results = {"config": {"obs_dim": OBS_DIM, "latent_dim": LATENT_DIM,
                          "steps": STEPS, "warmup": WARMUP, "ramp": RAMP,
                          "n_traj": N_TRAJ, "h_train": H_TRAIN,
                          "action_max": ACTION_MAX, "runs": [list(r) for r in RUNS]}}
    rows = []
    for kind, K, n_slots in RUNS:
        tag = f"{kind}_K{K}"
        print("\n" + "=" * 64 + f"\nMANIFOLD: {tag}  (n_slots={n_slots})\n" + "=" * 64)
        env = ManifoldEnv(kind, K, seed=SEED)
        data = env.sample_trajectories(N_TRAJ, H_TRAIN, seed=SEED)
        model = train(env, n_slots, data)
        metrics, _ = evaluate(model, env)
        results[tag] = metrics
        torch.save(model.state_dict(), out_dir / f"model_{tag}.pt")
        rows.append((tag, metrics))
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        save_json(results, out_dir / "results.json")     # checkpoint after each

    print("\n" + "=" * 64 + "\nSUMMARY (parallelizable T^K vs non-parallelizable S^2)\n"
          + "=" * 64)
    print(f"  {'manifold':>10} | {'plane_align':>11} {'orient':>7} {'const':>7} "
          f"{'commute':>8} {'roll@20':>8} {'windings':>18}")
    for tag, r in rows:
        print(f"  {tag:>10} | {r['frame_plane_align']:>11} "
              f"{r['frame_orient_consistency']:>7} {r['frame_const_align']:>7} "
              f"{r['commutativity_err_rel']:>8} {r['rollout_obs_rel@20']:>8} "
              f"{str(r['cycle_windings']):>18}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
