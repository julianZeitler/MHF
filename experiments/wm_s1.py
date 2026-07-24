"""S^1 world model: on-manifold walk vs standard latent updates (phase 1).

The environment is a point on a circle: state ``theta``, action ``u`` (signed
angle step), observation a fixed random linear map of low-order Fourier
features of ``theta`` into R^10 plus noise. Three world models share encoder,
decoder, and losses and differ ONLY in the latent transition:

  walk        z' = Ret(z + a(u) * P(z) g(z))   -- distance a(u) along a learned
              tangent section, then Hopfield retraction onto learned pattern
              slots. ``P(z)`` is the (stop-grad) tangent projector from the
              slot-attention covariance; ``g`` is the phase-0 learned section,
              kept UNNORMALIZED so orientation can heal through zero (a hard
              sign would block all gradients at d=1).
  retraction  z' = Ret(z + f(z, u))            -- free direction, same memory
              and retraction (isolates the frame discipline from the manifold
              constraint).
  free        z' = z + f(z, u)                 -- plain residual MLP baseline.

No consistency loss is imposed on ``g``: if the walk variant develops a
globally coherent action direction, it emerged from the prediction losses --
that is the hypothesis under test. Metrics probe the SHAPE of the learned
latent manifold: winding number (topology), loop closure over 2pi, open-loop
rollout error vs horizon, action compositionality.

Outputs (figures + results.json + model state) -> logs/<ts>_wm_s1/.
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

# Compute device/dtype. On CUDA we use float32 (consumer GPUs are ~1/64 at
# fp64, so fp64-on-GPU would be slower than CPU); on CPU we keep float64 for the
# tangent extraction's conditioning. Environments always generate in float64 on
# CPU (cheap, reproducible RNG); tensors are cast to (DEVICE, DTYPE) only at the
# model boundary. Override with MHF_DEVICE=cpu|cuda.
DEVICE = torch.device(os.environ.get(
    "MHF_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
DTYPE = torch.float32 if DEVICE.type == "cuda" else torch.float64

SEED = 0
OBS_DIM = 10
LATENT_DIM = 3
N_SLOTS = 64
N_TRAJ = 8000
H_TRAIN = 4            # BPTT rollout length of the training loss (all variants)
BATCH = 256
STEPS = 8000
WARMUP = 1000          # reconstruction-only steps (manifold must form first)
RAMP = 3000            # 1-step dynamics until here, then full H-step BPTT
LR = 1e-3
ACTION_MAX = 0.5
NOISE = 0.01
VARIANTS = ("walk", "retraction", "free")


# ── environment ───────────────────────────────────────────────────────────────
class CircleEnv:
    """theta in [0, 2pi); obs = W @ [cos k theta, sin k theta]_{k<=3} + noise."""

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(OBS_DIM, 6, generator=g, dtype=torch.float64) / np.sqrt(6)
        self._noise_g = torch.Generator().manual_seed(seed + 1)

    def features(self, theta: Tensor) -> Tensor:
        k = torch.arange(1, 4, dtype=torch.float64)
        ang = theta[:, None] * k[None, :]
        return torch.cat([torch.cos(ang), torch.sin(ang)], dim=1)   # (B, 6)

    def obs(self, theta: Tensor, noise: bool = True) -> Tensor:
        o = self.features(theta) @ self.W.T
        if noise:
            o = o + NOISE * torch.randn(o.shape, generator=self._noise_g,
                                        dtype=torch.float64)
        return o

    def sample_trajectories(self, n: int, H: int, seed: int = 0):
        """Random-action trajectories: obs ``(n, H+1, D)`` and actions ``(n, H)``."""
        g = torch.Generator().manual_seed(seed)
        th = 2 * np.pi * torch.rand(n, generator=g, dtype=torch.float64)
        us = ACTION_MAX * (2 * torch.rand(n, H, generator=g, dtype=torch.float64) - 1)
        obs = [self.obs(th)]
        for h in range(H):
            th = (th + us[:, h]) % (2 * np.pi)
            obs.append(self.obs(th))
        return torch.stack(obs, dim=1), us


# ── model pieces ──────────────────────────────────────────────────────────────
def mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1]).to(DTYPE)


class Memory(nn.Module):
    """Differentiable modern-Hopfield memory (euclidean, learned slots & beta)."""

    def __init__(self, n_slots: int, dim: int, beta0: float = 20.0):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(n_slots, dim, dtype=DTYPE))
        self.log_beta = nn.Parameter(torch.tensor(np.log(beta0), dtype=DTYPE))

    @property
    def beta(self) -> Tensor:
        return self.log_beta.exp()

    def attention(self, z: Tensor) -> Tensor:            # (B, n_slots)
        d2 = torch.cdist(z, self.slots) ** 2
        return torch.softmax(-0.5 * self.beta * d2, dim=1)

    def retract(self, z: Tensor) -> Tensor:              # one Hopfield update
        return self.attention(z) @ self.slots

    def tangent_projector(self, z: Tensor, iters: int = 30) -> Tensor:
        """Stop-grad rank-1 tangent projector from the attention covariance.

        Top eigenvector of ``C(z) = sum_a p_a (xi_a - mu)(xi_a - mu)^T`` via
        power iteration on ``C``. This is orders of magnitude faster than a
        batched ``eigh``/``svd`` on GPU (small-matrix cuSOLVER calls serialize
        badly) and, being pure matmul, it never hits the fp32 convergence
        failures ``eigh`` throws on near-degenerate covariances early in
        training. Enough iters to resolve the tangent given the spectral gap.
        """
        with torch.no_grad():
            p = self.attention(z)                        # (B, M)
            X = self.slots[None] - (p @ self.slots)[:, None, :]   # (B, M, p)
            Y = p.clamp_min(0).sqrt()[:, :, None] * X    # (B, M, p)
            C = Y.transpose(1, 2) @ Y                    # (B, p, p) = sum p X X^T
            v = C.sum(2)                                 # (B, p) data-dependent init
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
            for _ in range(iters):
                v = torch.einsum("bij,bj->bi", C, v)
                v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
            return v[:, :, None] * v[:, None, :]         # (B, p, p)


class WorldModel(nn.Module):
    """Encoder/decoder + one of the three latent transition mechanisms."""

    def __init__(self, variant: str):
        super().__init__()
        self.variant = variant
        self.enc = mlp([OBS_DIM, 64, 64, LATENT_DIM])
        self.dec = mlp([LATENT_DIM, 64, 64, OBS_DIM])
        if variant in ("walk", "retraction"):
            self.mem = Memory(N_SLOTS, LATENT_DIM)
        if variant == "walk":
            self.section = mlp([LATENT_DIM, 64, 64, LATENT_DIM])   # g(z)
            self.dist = mlp([1, 32, 1])                            # a(u)
        else:
            self.f = mlp([LATENT_DIM + 1, 64, 64, LATENT_DIM])

    def step(self, z: Tensor, u: Tensor) -> tuple[Tensor, Tensor | None]:
        """Latent transition; returns ``(z_next, unit_residual_or_None)``."""
        if self.variant == "walk":
            P = self.mem.tangent_projector(z)            # (B, p, p) stop-grad
            e = torch.einsum("bij,bj->bi", P, self.section(z))     # tangent vec
            a = self.dist(u[:, None])                    # (B, 1) signed distance
            z_next = self.mem.retract(z + a * e)
            unit = (e.norm(dim=1) - 1.0) ** 2            # soft |e| ~ 1
            return z_next, unit
        delta = self.f(torch.cat([z, u[:, None]], dim=1))
        if self.variant == "retraction":
            return self.mem.retract(z + delta), None
        return z + delta, None


# ── training ──────────────────────────────────────────────────────────────────
def train(variant: str, data, log_every: int = 1000):
    o_seq, us = data                                     # (n, H+1, D), (n, H)
    o_seq, us = o_seq.to(DEVICE, DTYPE), us.to(DEVICE, DTYPE)
    H = us.shape[1]
    torch.manual_seed(SEED)                              # same enc/dec init draw
    model = WorldModel(variant).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(SEED + 7)
    n = o_seq.shape[0]
    curves = {"recon": [], "pred": [], "latent": []}
    for step in range(STEPS):
        idx = torch.randint(0, n, (BATCH,), generator=g).to(DEVICE)
        ob, ub = o_seq[idx], us[idx]
        z = model.enc(ob[:, 0])
        recon = ((model.dec(z) - ob[:, 0]) ** 2).mean()
        loss = recon
        anchor = torch.zeros((), device=DEVICE, dtype=DTYPE)
        if hasattr(model, "mem"):
            # encoded states should be (near) fixed points of the memory
            anchor = ((model.mem.retract(z.detach()) - z.detach()) ** 2).mean()
            loss = loss + anchor
        pred = latent = torch.zeros((), device=DEVICE, dtype=DTYPE)
        if step >= WARMUP:
            # BPTT through an H-step open-loop rollout (identical for all
            # variants): penalizes compounding error, which a state-independent
            # walk cannot absorb into its transition -- the pressure lands on
            # the manifold's geometry instead. Depth is ramped (1 step until
            # RAMP): full-depth BPTT while the walk geometry is immature lets
            # the encoder escape the memory instead of learning dynamics.
            Hc = 1 if step < RAMP else H
            unit_acc = torch.zeros((), device=DEVICE, dtype=DTYPE)
            for h in range(Hc):
                z, unit = model.step(z, ub[:, h])
                pred = pred + ((model.dec(z) - ob[:, h + 1]) ** 2).mean()
                latent = latent + ((z - model.enc(ob[:, h + 1]).detach()) ** 2).mean()
                if unit is not None:
                    unit_acc = unit_acc + unit.mean()
            pred, latent = pred / Hc, latent / Hc
            loss = loss + pred + latent + 0.1 * unit_acc / Hc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k, v in (("recon", recon), ("pred", pred), ("latent", latent)):
            curves[k].append(float(v.detach()))
        if step % log_every == 0 or step == STEPS - 1:
            print(f"  [{variant}] step {step:>5}  recon {float(recon):.2e}  "
                  f"pred {float(pred):.2e}  latent {float(latent):.2e}  "
                  f"anchor {float(anchor):.2e}")
    return model, curves


# ── evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model: WorldModel, env: CircleEnv) -> dict:
    md = lambda x: x.to(DEVICE, DTYPE)                    # cast env tensors to model
    th_grid = torch.linspace(0, 2 * np.pi, 400, dtype=torch.float64)[:-1]
    Z = model.enc(md(env.obs(th_grid, noise=False)))     # (n, 3)

    # topology: winding number of the encoded circle in its top-2 PCA plane
    Zc = Z - Z.mean(0)
    _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
    xy = (Zc @ Vh[:2].T).cpu().numpy()
    ang = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    winding = float((ang[-1] - ang[0]) / (2 * np.pi))
    scale = float(Zc.norm(dim=1).mean())

    # loop closure: 2pi in K equal open-loop steps, no re-encoding
    K = 20
    u_step = torch.full((64,), 2 * np.pi / K, dtype=torch.float64)
    th0 = torch.linspace(0, 2 * np.pi, 64, dtype=torch.float64)
    z = z0 = model.enc(md(env.obs(th0, noise=False)))
    for _ in range(K):
        z = model.step(z, md(u_step))[0]
    closure_lat = float((z - z0).norm(dim=1).mean()) / max(scale, 1e-9)
    o_scale = float(env.obs(th0, noise=False).norm(dim=1).mean())
    closure_obs = float((model.dec(z) - md(env.obs(th0, noise=False)))
                        .norm(dim=1).mean()) / o_scale

    # open-loop rollout error vs horizon (obs space, relative)
    g = torch.Generator().manual_seed(123)
    m, H = 100, 30
    th = 2 * np.pi * torch.rand(m, generator=g, dtype=torch.float64)
    us = ACTION_MAX * (2 * torch.rand(H, m, generator=g, dtype=torch.float64) - 1)
    z = model.enc(md(env.obs(th, noise=False)))
    err_h = []
    for h in range(H):
        z = model.step(z, md(us[h]))[0]
        th = (th + us[h]) % (2 * np.pi)
        err_h.append(float((model.dec(z) - md(env.obs(th, noise=False)))
                           .norm(dim=1).mean()) / o_scale)

    # action compositionality: u in one step vs two half steps
    g2 = torch.Generator().manual_seed(321)
    thc = 2 * np.pi * torch.rand(256, generator=g2, dtype=torch.float64)
    uc = ACTION_MAX * (2 * torch.rand(256, generator=g2, dtype=torch.float64) - 1)
    zc = model.enc(md(env.obs(thc, noise=False)))
    whole = model.step(zc, md(uc))[0]
    half = model.step(model.step(zc, md(uc / 2))[0], md(uc / 2))[0]
    compose = float((whole - half).norm(dim=1).mean()) / max(scale, 1e-9)

    out = {}
    if hasattr(model, "section"):
        # emergent consistency of the learned section: alignment with the true
        # latent tangent (finite differences along the encoded circle) and
        # global orientation coherence -- nothing in training enforced either.
        dZ = torch.roll(Z, -1, 0) - torch.roll(Z, 1, 0)
        tang = dZ / dZ.norm(dim=1, keepdim=True)
        P = model.mem.tangent_projector(Z)
        e = torch.einsum("bij,bj->bi", P, model.section(Z))
        cosang = (e * tang).sum(1) / e.norm(dim=1).clamp_min(1e-12)
        maj = float(max((cosang > 0).double().mean(), (cosang < 0).double().mean()))
        out["section_median_abs_cos"] = round(float(cosang.abs().median()), 4)
        out["section_orientation_consistency"] = round(maj, 4)

    return {**out, "winding_number": round(winding, 3),
            "loop_closure_latent_rel": round(closure_lat, 4),
            "loop_closure_obs_rel": round(closure_obs, 4),
            "rollout_obs_rel_by_horizon": {str(h + 1): round(e, 4)
                                           for h, e in enumerate(err_h)
                                           if h + 1 in (1, 5, 10, 20, 30)},
            "compose_err_rel": round(compose, 4)}, Z, err_h


# ── plots ─────────────────────────────────────────────────────────────────────
def plot_latents(latents: dict, th_grid: np.ndarray, save_path: Path) -> None:
    fig = plt.figure(figsize=(15, 5))
    for i, (name, Z) in enumerate(latents.items(), start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        Z = Z.cpu().numpy()
        sc = ax.scatter(Z[:, 0], Z[:, 1], Z[:, 2], c=th_grid, cmap="hsv", s=8)
        ax.set_title(name)
        fig.colorbar(sc, ax=ax, label=r"$\theta$", shrink=0.6)
    fig.suptitle("Learned latent manifolds (color = true angle)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close(fig)


def plot_rollouts(rollouts: dict, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, err in rollouts.items():
        ax.plot(range(1, len(err) + 1), err, "o-", label=name, markersize=4)
    ax.set_xlabel("open-loop horizon (steps)")
    ax.set_ylabel("relative obs error")
    ax.set_title("Open-loop rollout error vs horizon")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir = run_dir("wm_s1")
    env = CircleEnv(seed=SEED)
    data = env.sample_trajectories(N_TRAJ, H_TRAIN, seed=SEED)
    results = {"config": {"obs_dim": OBS_DIM, "latent_dim": LATENT_DIM,
                          "n_slots": N_SLOTS, "steps": STEPS, "warmup": WARMUP,
                          "batch": BATCH, "lr": LR, "action_max": ACTION_MAX,
                          "n_traj": N_TRAJ, "h_train": H_TRAIN, "noise": NOISE}}

    latents, rollouts = {}, {}
    th_grid = np.linspace(0, 2 * np.pi, 400)[:-1]
    for variant in VARIANTS:
        print("\n" + "=" * 64 + f"\nVARIANT: {variant}\n" + "=" * 64)
        model, _ = train(variant, data)
        metrics, Z, err_h = evaluate(model, env)
        results[variant] = metrics
        latents[variant] = Z
        rollouts[variant] = err_h
        torch.save(model.state_dict(), out_dir / f"model_{variant}.pt")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        if variant == "walk":
            beta = float(model.mem.beta)
            results["walk"]["learned_beta"] = round(beta, 3)
            print(f"  learned beta: {beta:.3f}")

    plot_latents(latents, th_grid, out_dir / "latent_manifolds.png")
    plot_rollouts(rollouts, out_dir / "rollout_error.png")
    save_json(results, out_dir / "results.json")

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    print(f"  {'variant':>11} | {'winding':>7} {'closure(obs)':>12} "
          f"{'rollout@30':>10} {'compose':>8}")
    for v in VARIANTS:
        r = results[v]
        print(f"  {v:>11} | {r['winding_number']:>7} "
              f"{r['loop_closure_obs_rel']:>12} "
              f"{r['rollout_obs_rel_by_horizon'].get('30', float('nan')):>10} "
              f"{r['compose_err_rel']:>8}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
