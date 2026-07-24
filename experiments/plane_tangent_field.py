"""
Modern Hopfield experiment -- tangent field of a 2-D plane embedded in 3-D,
shown in the plane's own 2-D coordinates.

Patterns are noisy samples of a tilted plane (normal (1,1,1)/sqrt(3)). At any
point the energy Hessian is 3x3 with:
  - two small / near-marginal eigenvalues whose eigenvectors span the in-plane
    TANGENT (the 2-D manifold), and
  - one eigenvalue ~1 whose eigenvector is the off-plane NORMAL.

Over a grid of on-plane points we take the two tangent eigenvectors, project them
into the plane's own (u, v) coordinates, and draw them colored by eigenvalue sign
(red < 0, blue >= 0), length by variance. The normal eigenvector has ~no in-plane
component, so it correctly does not appear.

Output (+ config.json / stats.json) goes to logs/<timestamp>_plane_tangent_field/.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json
from visualization import plot_hessian_field

# ── parameters ────────────────────────────────────────────────────────────────
N = 2500
beta = 1.0
mode = "euclidean"
half = 2.0             # square patch is [-half, half]^2 in plane coordinates
noise_std = 0.08       # off-plane jitter along the normal
grid = 15              # grid resolution for the projected field
seed = 0

config = {"N": N, "beta": beta, "mode": mode, "half": half,
          "noise_std": noise_std, "grid": grid, "seed": seed}

torch.manual_seed(seed)


def _unit(t: torch.Tensor) -> torch.Tensor:
    return t / t.norm()


# ── tilted plane basis (normal not aligned with any axis), all float64 ───────
normal = _unit(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64))
u = _unit(torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64))     # in-plane basis 1
v = _unit(torch.linalg.cross(normal, u))                            # in-plane basis 2
center = torch.zeros(3, dtype=torch.float64)
config["plane"] = {"normal": normal.tolist(), "u": u.tolist(), "v": v.tolist()}
print(f"plane normal = {normal.numpy().round(3)}  u = {u.numpy().round(3)}  v = {v.numpy().round(3)}")

# ── noisy samples from the square patch ──────────────────────────────────────
ab = ((torch.rand(N, 2, dtype=torch.float64) * 2 - 1) * half)
X = center + ab[:, 0:1] * u + ab[:, 1:2] * v + noise_std * torch.randn(N, 1, dtype=torch.float64) * normal
hop = ModernHopfield(X, beta=beta, similarity=mode)


def eig_on_plane(a: float, b: float):
    x = center + a * u + b * v
    return torch.linalg.eigh(hop.hessian(x))           # ascending; evals, evecs(cols)


# ── diagnostic at the patch centre ───────────────────────────────────────────
ev0, V0 = eig_on_plane(0.0, 0.0)
in_plane = [float(1.0 - (V0[:, i] @ normal) ** 2) for i in range(3)]   # 1 = in plane, 0 = normal
print(f"\nHessian eigenvalues at centre: {ev0.numpy().round(4)}")
print(f"  in-plane fraction per eigenvector: {np.round(in_plane, 3)}")
print("  -> two in-plane tangents (small eigenvalue) + one off-plane normal (~1)")

# ── tangent eigenvectors projected into the plane's (u, v) chart ─────────────
g = torch.linspace(-half, half, grid, dtype=torch.float64)
pa, pb = [], []
qu, qv, qc = [[], []], [[], []], [[], []]              # per tangent rank: u-comp, v-comp, colour
normal_leak = []
for a in g:
    for b in g:
        ev, V = eig_on_plane(float(a), float(b))
        pa.append(float(a)); pb.append(float(b))
        for i in range(2):                             # the two tangent eigenvectors
            cu, cv = float(V[:, i] @ u), float(V[:, i] @ v)
            s = -1.0 if (cu < 0 or (cu == 0 and cv < 0)) else 1.0     # orient into +u half-plane
            qu[i].append(s * cu); qv[i].append(s * cv)
            qc[i].append("crimson" if ev[i] < 0 else "royalblue")
        normal_leak.append(float((V[:, 2] @ u) ** 2 + (V[:, 2] @ v) ** 2))
print(f"normal eigenvector mean in-plane leakage (want ~0): {np.mean(normal_leak):.2e}")

# ── plot ──────────────────────────────────────────────────────────────────────
cell = (2 * half) / (grid - 1)
fig, ax = plt.subplots(figsize=(7.2, 6.8))
proj = ab.numpy()                                      # patterns in (u, v) coords
ax.scatter(proj[:, 0], proj[:, 1], s=6, c="0.6", alpha=0.45, zorder=1, label="patterns")
for i in range(2):
    U, Vv = np.array(qu[i]), np.array(qv[i])
    ax.quiver(pa, pb, U * cell * 0.42, Vv * cell * 0.42, color=qc[i], angles="xy",
              scale_units="xy", scale=1.0, pivot="tail", width=0.004,
              headwidth=2.5, headlength=2.5, headaxislength=2.2, zorder=4)
handles = [Line2D([0], [0], color="crimson", lw=2.2, label=r"tangent eigvec  $\lambda<0$"),
           Line2D([0], [0], color="royalblue", lw=2.2, label=r"tangent eigvec  $\lambda\geq 0$")]
ax.legend(handles=handles, fontsize=8, loc="upper right")
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("plane coordinate $a$ (along $u$)")
ax.set_ylabel("plane coordinate $b$ (along $v$)")
ax.set_title(f"Tangent eigenvectors on the plane, in (u, v) coordinates (β={beta})")
fig.tight_layout()

out_dir = run_dir("plane_tangent_field")
png_path = out_dir / "plane_tangent_field_2d.png"
fig.savefig(png_path, dpi=150)
print(f"Saved {png_path}")

# ── in-plane Hessian tensor field (3x3 Hessian restricted to the (u, v) block) ─
P = torch.stack([u, v], dim=1)                         # (3, 2) tangent basis


def inplane_hessian(a: float, b: float):
    x = center + a * u + b * v
    return (P.T @ hop.hessian(x) @ P).numpy()          # (2, 2) curvature in (u, v)


lim = half * 1.12
plot_hessian_field(
    xlim=(-lim, lim), ylim=(-lim, lim),
    save_path=str(out_dir / "plane_hessian_field.png"),
    bg_grid=80, glyph_grid=13,
    hessian_fn=inplane_hessian, patterns_xy=ab.numpy(), beta=beta,
    xlabel="plane coordinate $a$ (along $u$)", ylabel="plane coordinate $b$ (along $v$)",
    title=f"In-plane Hessian tensor field on the plane (β={beta})",
)

stats = {"eigenvalues_at_centre": ev0.tolist(),
         "in_plane_fraction_per_eigenvector": in_plane,
         "normal_in_plane_leakage_mean": float(np.mean(normal_leak))}
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")
