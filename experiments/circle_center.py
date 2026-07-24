"""
Modern Hopfield Network experiment -- walks starting at the CENTRE of a circle.

The noisy circle (radius r) is a 1-D manifold; its centre is the energy *peak*
inside the ring. There the Hessian is (nearly) isotropic and -- because
beta*r^2/2 > 1 -- has TWO negative eigenvalues: a local maximum in every
direction, with no flat tangent at all.

Contrast the two manifold walks from that peak:
  * flattest-eigenvector walk follows the least-curved direction even though it is
    negative, so it rolls downhill off the peak, out to the ring, then along it.
  * skip_negative walk finds NO nonnegative direction at the peak, so it cannot
    take a step -- it stays stuck at the centre.

Outputs (figure + config.json + stats.json) go to logs/<timestamp>_circle_center/.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json
from visualization import (plot_energy_cross_section, plot_hessian_field,
                           plot_tangent_field, plot_walks)

# ── same noisy circle as experiments/walks.py ────────────────────────────────
N = 180
beta = 8.0
r = 2.0
center = (1.0, 2.0)
mode = "euclidean"
noise_std = 0.12
step_size = 0.15
steps = 90               # circumference 2*pi*r ~ 12.6, so ~one loop once on the ring
seed = 0

config = {"N": N, "beta": beta, "r": r, "center": list(center), "mode": mode,
          "noise_std": noise_std, "step_size": step_size, "steps": steps, "seed": seed}

# ── sample patterns on a noisy circle ────────────────────────────────────────
torch.manual_seed(seed)
cx, cy = center
theta = torch.linspace(0, 2 * np.pi, N + 1)[:-1]
radii = r + noise_std * torch.randn(N)
X = torch.stack([cx + radii * torch.cos(theta),
                 cy + radii * torch.sin(theta)], dim=1)      # (N, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── eigenstructure at the centre (the peak) ──────────────────────────────────
S = torch.tensor([cx, cy], dtype=torch.float64)
g = hop.energy_grad(S)
evals, evecs = torch.linalg.eigh(hop.hessian(S))
print(f"centre {S.tolist()}   |grad|={g.norm():.3e}   (critical point / peak)")
print(f"Hessian eigenvalues at centre: {evals.numpy().round(4)}  "
      f"(beta*r^2/2 = {beta * r * r / 2:.2f} -> both negative)")

# ── two walks from the centre ────────────────────────────────────────────────
walk_flat = hop.manifold_walk(S, step_size, steps, k=1, retract=0.0,
                              direction=None, skip_negative=False)
walk_nonneg = hop.manifold_walk(S, step_size, steps, k=1, retract=0.0,
                                direction=None, skip_negative=True)

walk_stats = {}
for name, traj in [("flattest_incl_negative", walk_flat), ("nonnegative_only", walk_nonneg)]:
    dist = (traj[-1] - S).norm().item()
    walk_stats[name] = {"n_steps": len(traj) - 1, "end": traj[-1].tolist(),
                        "dist_from_centre": dist}
    print(f"{name:24s}: {len(traj) - 1:3d} steps, end {traj[-1].numpy().round(3)}, "
          f"dist from centre = {dist:.3f}")

stats = {"grad_norm_at_centre": g.norm().item(),
         "eigenvalues_at_centre": evals.tolist(),
         "walks": walk_stats}

# ── outputs -> logs/<timestamp>_circle_center/ ───────────────────────────────
out_dir = run_dir("circle_center")
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")

pad = r * 0.6
xlim = (cx - r - pad, cx + r + pad)
ylim = (cy - r - pad, cy + r + pad)
plot_walks(
    X, beta,
    walks=[("walk: flattest eigvec (incl. λ<0)", walk_flat, "tab:purple"),
           ("walk: nonnegative dirs only (stuck)", walk_nonneg, "darkorange")],
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "circle_center_walks.png"),
    mode=mode, connect_patterns=False, step_markers=True, legend_loc="upper right",
    title=f"Walks from the circle centre (peak): flattest vs nonnegative (β={beta})",
)

plot_tangent_field(
    hop, xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "circle_center_tangent_field.png"),
    grid=20, connect_patterns=False,
    title=f"Hessian eigenvector field on the circle (β={beta})",
)

plot_hessian_field(
    hop, xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "circle_center_hessian_field.png"),
    bg_grid=100, glyph_grid=15,
    title=f"Hessian tensor field on the circle (β={beta})",
)

# horizontal cut through the centre: valley at each ring crossing (xi_1 = cx +- r)
# and a concave dome (shaded) across the whole interior, peaking at the centre.
plot_energy_cross_section(
    hop, p0=(xlim[0], cy), p1=(xlim[1], cy), coord=0,
    save_path=str(out_dir / "circle_center_cross_section.png"),
    marks=[(cx - r, "ring"), (cx, "centre"), (cx + r, "ring")],
    title=f"Horizontal energy cross-section through the centre (β={beta})",
)
