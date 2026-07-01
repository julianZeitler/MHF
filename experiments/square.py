"""
Modern Hopfield Network experiment — noisy square manifold.
Dynamics via the unified ModernHopfield class (row-major patterns, (N, 2)).
"""
import sys
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json, trajectory_stats
from visualization import plot_2d, plot_1d, plot_lse

# ── parameters ──────────────────────────────────────────────────────────────
N_per_side = 60
beta = 10.0
max_steps = 200
tol = 1e-7
mode = "euclidean"  # "dot" or "euclidean"

# ── square geometry ─────────────────────────────────────────────────────────
center = torch.tensor([0.0, 0.0])
half_side = 1.5
noise_std = 0.08

config = {"N_per_side": N_per_side, "beta": beta, "max_steps": max_steps,
          "tol": tol, "mode": mode, "half_side": half_side, "noise_std": noise_std}

torch.manual_seed(7)
t = torch.linspace(0, 1, N_per_side + 1)[:-1]

_corners = [
    ([-1, -1], [ 1, -1]),  # bottom
    ([ 1, -1], [ 1,  1]),  # right
    ([ 1,  1], [-1,  1]),  # top
    ([-1,  1], [-1, -1]),  # left
]

sides = []
for (start, end) in _corners:
    s = torch.tensor(start, dtype=torch.float32) * half_side + center
    e = torch.tensor(end,   dtype=torch.float32) * half_side + center
    pts = s[None, :] + (e - s)[None, :] * t[:, None]      # (N_per_side, 2)
    pts = pts + noise_std * torch.randn_like(pts)
    sides.append(pts)

X = torch.cat(sides, dim=0)  # (4*N_per_side, 2)

# ── ideal (noiseless) square for 1D energy plot ─────────────────────────────
N_eval = 200
t_ideal = torch.linspace(0, 1, N_eval // 4 + 1)[:-1]
ideal_sides = []
for (start, end) in _corners:
    s = torch.tensor(start, dtype=torch.float32) * half_side + center
    e = torch.tensor(end,   dtype=torch.float32) * half_side + center
    ideal_sides.append(s[None, :] + (e - s)[None, :] * t_ideal[:, None])
X_ideal = torch.cat(ideal_sides, dim=0)  # (N_eval, 2)
perimeter = torch.linspace(0, 4 * 2 * half_side, X_ideal.shape[0] + 1)[:-1]

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── starting points ──────────────────────────────────────────────────────────
xi_on  = torch.tensor([1.2, 0.8], dtype=torch.float32)
xi_off = torch.tensor([0.0, 0.0], dtype=torch.float32)

# ── run dynamics ─────────────────────────────────────────────────────────────
traj_on  = hop.run(xi_on, max_steps, tol)
traj_off = hop.run(xi_off, max_steps, tol)

print(f"Near-edge start: {xi_on.numpy()}  →  converged: {traj_on[-1].numpy()}  ({len(traj_on)-1} steps)")
print(f"Center start:    {xi_off.numpy()} →  converged: {traj_off[-1].numpy()} ({len(traj_off)-1} steps)")

# ── outputs -> logs/<timestamp>_square/ ──────────────────────────────────────
out_dir = run_dir("square")
save_json(config, out_dir / "config.json")
save_json(trajectory_stats([("near_edge", traj_on), ("center", traj_off)]),
          out_dir / "stats.json")

pad = 1.0
xlim = (X[:, 0].min().item() - pad, X[:, 0].max().item() + pad)
ylim = (X[:, 1].min().item() - pad, X[:, 1].max().item() + pad)

plot_2d(
    X, traj_on, traj_off, beta,
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "2d_square_energy.png"),
    mode=mode,
    connect_patterns=False,
)
plot_1d(
    X, perimeter, beta,
    save_path=str(out_dir / "1d_square_energy.png"),
    xlabel="perimeter arc length",
    title="Energy along ideal square perimeter",
    mode=mode,
    X_eval=X_ideal,
)
plot_lse(
    X, beta,
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "2d_square_lse.png"),
    mode=mode,
    connect_patterns=False,
)
