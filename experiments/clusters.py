"""
Modern Hopfield Network experiment — two Gaussian clusters.
Dynamics via the unified ModernHopfield class (row-major patterns, (N, 2)).
"""
import sys
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json, trajectory_stats
from visualization import plot_2d, plot_lse

# ── parameters ──────────────────────────────────────────────────────────────
N_per_cluster = 30
beta = 10.0
max_steps = 200
tol = 1e-7
mode = "euclidean"  # "dot" or "euclidean"

# ── cluster centers and spread ──────────────────────────────────────────────
center_a = torch.tensor([-1.5, 1.0])
center_b = torch.tensor([2.0, -0.5])
std = 0.4

config = {"N_per_cluster": N_per_cluster, "beta": beta, "max_steps": max_steps,
          "tol": tol, "mode": mode, "center_a": center_a.tolist(),
          "center_b": center_b.tolist(), "std": std}

torch.manual_seed(42)
cluster_a = center_a + std * torch.randn(N_per_cluster, 2)
cluster_b = center_b + std * torch.randn(N_per_cluster, 2)
X = torch.cat([cluster_a, cluster_b], dim=0)  # (2*N_per_cluster, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── starting points ──────────────────────────────────────────────────────────
xi_on  = torch.tensor([-1.0, 0.5], dtype=torch.float32)
xi_off = torch.tensor([0.3, 0.3], dtype=torch.float32)

# ── run dynamics ─────────────────────────────────────────────────────────────
traj_on  = hop.run(xi_on, max_steps, tol)
traj_off = hop.run(xi_off, max_steps, tol)

print(f"Near-A start: {xi_on.numpy()}  →  converged: {traj_on[-1].numpy()}  ({len(traj_on)-1} steps)")
print(f"Between start: {xi_off.numpy()} →  converged: {traj_off[-1].numpy()} ({len(traj_off)-1} steps)")

# ── outputs -> logs/<timestamp>_clusters/ ────────────────────────────────────
out_dir = run_dir("clusters")
save_json(config, out_dir / "config.json")
save_json(trajectory_stats([("near_A", traj_on), ("between", traj_off)]),
          out_dir / "stats.json")

pad = 1.5
xlim = (X[:, 0].min().item() - pad, X[:, 0].max().item() + pad)
ylim = (X[:, 1].min().item() - pad, X[:, 1].max().item() + pad)

plot_2d(
    X, traj_on, traj_off, beta,
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "2d_clusters_energy.png"),
    mode=mode,
    connect_patterns=False,
)
plot_lse(
    X, beta,
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "2d_clusters_lse.png"),
    mode=mode,
    connect_patterns=False,
)
