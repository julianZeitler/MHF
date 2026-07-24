"""Does the rank-1 learned section stay globally coherent for 1-D manifolds of
increasing geometric complexity, all embedded in a high-dim latent (D=128)?

Every manifold here is intrinsically 1-D (topologically S^1), so the walk
mechanism is UNCHANGED -- scalar action, rank-1 tangent projector P = q q^T,
oriented by the learned section g. What varies is the SHAPE the latent must
take, set by the observation's base curve r(theta):

  circle   r = (cos t, sin t)                         constant curvature
  ellipse  r = (cos t, 0.35 sin t)                    2-fold curvature swing
  wavy     r = (1 + .35 cos 3t)*(cos t, sin t)        3-fold curvature, smooth
  trefoil  r = (sin t + 2 sin 2t,                     non-planar KNOT (needs a
                cos t - 2 cos 2t, -sin 3t)            genuinely 3-d embedding)

obs = W @ r(theta) + noise, W: (OBS_DIM x m). The encoder is free, so recon
pressure forces the latent to mirror r's geometry. The test: as curvature
grows and the embedding stops being planar, does P still recover a clean
tangent line and does g still commit to ONE orientation around the loop?

Everything else (steps, warmup, ramp, slots, seed, losses) is wm_s1's. Only
the walk variant is trained. Runs at D=128 (plus D=3 trefoil control).

Outputs -> logs/<ts>_section_manifolds/.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import wm_s1
from wm_s1 import train, evaluate, OBS_DIM, NOISE, ACTION_MAX
from runs import run_dir, save_json


# ── base curves r(theta) -> (B, m) ────────────────────────────────────────────
def circle(t: Tensor) -> Tensor:
    return torch.stack([torch.cos(t), torch.sin(t)], dim=1)


def ellipse(t: Tensor) -> Tensor:
    return torch.stack([torch.cos(t), 0.35 * torch.sin(t)], dim=1)


def wavy(t: Tensor) -> Tensor:
    r = 1.0 + 0.35 * torch.cos(3 * t)
    return torch.stack([r * torch.cos(t), r * torch.sin(t)], dim=1)


def trefoil(t: Tensor) -> Tensor:
    return torch.stack([torch.sin(t) + 2 * torch.sin(2 * t),
                        torch.cos(t) - 2 * torch.cos(2 * t),
                        -torch.sin(3 * t)], dim=1)


CURVES = {"circle": circle, "ellipse": ellipse, "wavy": wavy, "trefoil": trefoil}


class CurveEnv:
    """theta in [0, 2pi); obs = W @ r(theta) + noise. Same .obs / .sample_
    trajectories interface as wm_s1.CircleEnv so train/evaluate work unchanged."""

    def __init__(self, curve, seed: int = 0):
        self.curve = curve
        g = torch.Generator().manual_seed(seed)
        m = curve(torch.zeros(1, dtype=torch.float64)).shape[1]
        self.W = torch.randn(OBS_DIM, m, generator=g, dtype=torch.float64) / np.sqrt(m)
        self._noise_g = torch.Generator().manual_seed(seed + 1)

    def obs(self, theta: Tensor, noise: bool = True) -> Tensor:
        o = self.curve(theta) @ self.W.T
        if noise:
            o = o + NOISE * torch.randn(o.shape, generator=self._noise_g,
                                        dtype=torch.float64)
        return o

    def sample_trajectories(self, n: int, H: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        th = 2 * np.pi * torch.rand(n, generator=g, dtype=torch.float64)
        us = ACTION_MAX * (2 * torch.rand(n, H, generator=g, dtype=torch.float64) - 1)
        obs = [self.obs(th)]
        for h in range(H):
            th = (th + us[:, h]) % (2 * np.pi)
            obs.append(self.obs(th))
        return torch.stack(obs, dim=1), us


# manifolds to run: (name, latent_dim)
RUNS = [("circle", 128), ("ellipse", 128), ("wavy", 128), ("trefoil", 128),
        ("trefoil", 3)]


def main() -> None:
    torch.manual_seed(wm_s1.SEED)
    np.random.seed(wm_s1.SEED)
    out_dir = run_dir("section_manifolds")
    results = {"config": {"steps": wm_s1.STEPS, "warmup": wm_s1.WARMUP,
                          "ramp": wm_s1.RAMP, "n_slots": wm_s1.N_SLOTS,
                          "h_train": wm_s1.H_TRAIN}}
    rows = []
    for name, D in RUNS:
        tag = f"{name}_D{D}"
        print("\n" + "=" * 64 + f"\nMANIFOLD: {name}   LATENT_DIM = {D}\n" + "=" * 64)
        env = CurveEnv(CURVES[name], seed=wm_s1.SEED)
        data = env.sample_trajectories(wm_s1.N_TRAJ, wm_s1.H_TRAIN, seed=wm_s1.SEED)
        wm_s1.LATENT_DIM = D
        model, _ = train("walk", data)
        metrics, Z, _ = evaluate(model, env)
        metrics["learned_beta"] = round(float(model.mem.beta), 3)
        results[tag] = metrics
        rows.append((tag, metrics, Z))
        for k in ("section_orientation_consistency", "section_median_abs_cos",
                  "winding_number", "loop_closure_obs_rel",
                  "compose_err_rel", "learned_beta"):
            print(f"  {k}: {metrics[k]}")

    save_json(results, out_dir / "results.json")

    # latent shape (top-3 PCA) per manifold, colored by true angle
    th_grid = np.linspace(0, 2 * np.pi, 400)[:-1]
    n = len(rows)
    fig = plt.figure(figsize=(4 * n, 4))
    for i, (tag, m, Z) in enumerate(rows, start=1):
        Zc = (Z - Z.mean(0))
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        P3 = (Zc @ Vh[:3].T).cpu().numpy()
        ax = fig.add_subplot(1, n, i, projection="3d")
        ax.scatter(P3[:, 0], P3[:, 1], P3[:, 2], c=th_grid, cmap="hsv", s=6)
        ax.set_title(f"{tag}\norient={m['section_orientation_consistency']} "
                     f"|cos|={m['section_median_abs_cos']}", fontsize=9)
    fig.suptitle("Learned latent manifolds (top-3 PCA, color = true angle)")
    fig.tight_layout()
    fig.savefig(out_dir / "latent_manifolds.png", dpi=150)
    print(f"Saved {out_dir / 'latent_manifolds.png'}")
    plt.close(fig)

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    print(f"  {'manifold':>12} | {'orient':>7} {'|cos|':>7} {'winding':>8} "
          f"{'closure':>8} {'compose':>8}")
    for tag, m, _ in rows:
        print(f"  {tag:>12} | {m['section_orientation_consistency']:>7} "
              f"{m['section_median_abs_cos']:>7} {m['winding_number']:>8} "
              f"{m['loop_closure_obs_rel']:>8} {m['compose_err_rel']:>8}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
