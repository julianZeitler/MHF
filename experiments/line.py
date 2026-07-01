"""
Modern Hopfield Network experiment — line manifold.
Line: g(t) = t*(1,2) + (1,0),  t ∈ [t_min, t_max]
Dynamics via the unified ModernHopfield class (row-major patterns, (N, 2)).
"""
import sys
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json, trajectory_stats
from visualization import plot_2d, plot_1d, plot_lse

# ── parameters ──────────────────────────────────────────────────────────────
N = 60
beta = 100.0
t_min, t_max = -1.0, 1.0
max_steps = 200
tol = 1e-7
mode = "euclidean"  # "dot" or "euclidean"

config = {"N": N, "beta": beta, "t_min": t_min, "t_max": t_max,
          "max_steps": max_steps, "tol": tol, "mode": mode}

# ── sample patterns on line x = t*(1,2) + (1,0) ─────────────────────────────
t_vals = torch.linspace(t_min, t_max, N)
X = torch.stack([1 + t_vals, 2 * t_vals], dim=1)   # (N, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── starting points ──────────────────────────────────────────────────────────
t_on = -0.6
xi_on  = torch.tensor([1 + t_on, 2 * t_on], dtype=torch.float32)
xi_off = torch.tensor([-0.5, 2.5], dtype=torch.float32)

# ── run dynamics ─────────────────────────────────────────────────────────────
traj_on  = hop.run(xi_on, max_steps, tol)
traj_off = hop.run(xi_off, max_steps, tol)

print(f"On-line  start: {xi_on.numpy()}  →  converged: {traj_on[-1].numpy()}  ({len(traj_on)-1} steps)")
print(f"Off-line start: {xi_off.numpy()} →  converged: {traj_off[-1].numpy()} ({len(traj_off)-1} steps)")

# ── outputs -> logs/<timestamp>_line/ ────────────────────────────────────────
out_dir = run_dir("line")
save_json(config, out_dir / "config.json")
save_json(trajectory_stats([("on_line", traj_on), ("off_line", traj_off)]),
          out_dir / "stats.json")

plot_2d(X, traj_on, traj_off, beta, save_path=str(out_dir / "2d_line_energy.png"), mode=mode)
plot_1d(X, t_vals, beta, save_path=str(out_dir / "1d_line_energy.png"), mode=mode)
plot_lse(X, beta, save_path=str(out_dir / "2d_line_lse.png"), mode=mode)
