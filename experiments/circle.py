"""
Modern Hopfield Network experiment — circle manifold.
Patterns: x_i = center + r*(cos θ_i, sin θ_i),  θ ∈ [0, 2π)
Dynamics via the unified ModernHopfield class (row-major patterns, (N, 2)).
"""
import sys
import torch
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json, trajectory_stats
from visualization import plot_2d, plot_1d, plot_lse

# ── parameters ──────────────────────────────────────────────────────────────
N = 60
beta = 10.0
r = 2.0
center = (1, 2)    # ← adjust circle center here
max_steps = 200
tol = 1e-7
mode = "euclidean"  # "dot" or "euclidean"

config = {"N": N, "beta": beta, "r": r, "center": list(center),
          "max_steps": max_steps, "tol": tol, "mode": mode}

# ── sample patterns on circle ────────────────────────────────────────────────
cx, cy = center
theta_vals = torch.linspace(0, 2 * np.pi, N + 1)[:-1]
X = torch.stack([cx + r * torch.cos(theta_vals),
                 cy + r * torch.sin(theta_vals)], dim=1)  # (N, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── starting points ──────────────────────────────────────────────────────────
theta_on = np.pi / 5
xi_on  = torch.tensor([cx + r * np.cos(theta_on), cy + r * np.sin(theta_on)], dtype=torch.float32)
xi_off = torch.tensor([cx + 0.3, cy + 0.4], dtype=torch.float32)

# ── run dynamics ─────────────────────────────────────────────────────────────
traj_on  = hop.run(xi_on, max_steps, tol)
traj_off = hop.run(xi_off, max_steps, tol)

print(f"On-circle  start: {xi_on.numpy()}  →  converged: {traj_on[-1].numpy()}  ({len(traj_on)-1} steps)")
print(f"Off-circle start: {xi_off.numpy()} →  converged: {traj_off[-1].numpy()} ({len(traj_off)-1} steps)")

# ── outputs -> logs/<timestamp>_circle/ ──────────────────────────────────────
out_dir = run_dir("circle")
save_json(config, out_dir / "config.json")
save_json(trajectory_stats([("on_circle", traj_on), ("off_circle", traj_off)]),
          out_dir / "stats.json")

pad = r * 0.8
lim_x = (cx - r - pad, cx + r + pad)
lim_y = (cy - r - pad, cy + r + pad)
plot_2d(
    X, traj_on, traj_off, beta,
    xlim=lim_x, ylim=lim_y,
    save_path=str(out_dir / "2d_circle_energy.png"),
    mode=mode,
)
plot_1d(
    X, theta_vals, beta,
    save_path=str(out_dir / "1d_circle_energy.png"),
    xlabel=r"$\theta$ (angle)",
    title="Energy along the circle",
    mode=mode,
)
plot_lse(
    X, beta,
    xlim=lim_x, ylim=lim_y,
    save_path=str(out_dir / "2d_circle_lse.png"),
    mode=mode,
)
