"""
Modern Hopfield Network experiment — tilted noisy plane (2-D manifold) in 3-D.

Patterns are noisy samples from a square patch of a plane whose normal is
(1,1,1)/sqrt(3) -- all components nonzero, so the plane is not parallel to any
coordinate plane. The plane is a 2-D manifold embedded in 3-D, so the Hessian-
based tangent-dimension estimate should come out as 2. This experiment prints
that estimate (at the retrieval point, across on-plane points, and along a
manifold walk) and renders the walks over the plane in an interactive 3-D plot.
Outputs (figure + config.json + stats.json) go to logs/<timestamp>_plane/.
"""
import sys
from collections import Counter
from pathlib import Path

import torch
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json

# ── parameters ──────────────────────────────────────────────────────────────
N = 400
beta = 4.0
mode = "euclidean"     # "dot" or "euclidean"
half = 2.0             # square patch is [-half, half]^2 in plane coordinates
noise_std = 0.08       # off-plane (normal-direction) jitter
step_size = 0.15
steps = 60
retract = 0.3          # predictor-corrector strength for manifold_walk
seed = 0

config = {
    "N": N, "beta": beta, "mode": mode, "half": half, "noise_std": noise_std,
    "step_size": step_size, "steps": steps, "retract": retract, "seed": seed,
}

torch.manual_seed(seed)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


# ── tilted plane basis (normal not aligned with any axis) ────────────────────
normal = _unit(torch.tensor([1.0, 1.0, 1.0]))      # not parallel to any coord plane
u = _unit(torch.tensor([1.0, -1.0, 0.0]))          # in-plane basis vector 1
v = _unit(torch.linalg.cross(normal, u))           # in-plane basis vector 2
center = torch.tensor([0.0, 0.0, 0.0])
config["plane"] = {"normal": normal.tolist(), "u": u.tolist(), "v": v.tolist(),
                   "center": center.tolist()}
print(f"plane normal = {normal.numpy()}  (all components nonzero -> tilted)")


def plane_point(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return center + a * u + b * v


# ── noisy samples from the square patch ──────────────────────────────────────
ab = (torch.rand(N, 2) * 2 - 1) * half             # plane coordinates (N, 2)
X = center + ab[:, 0:1] * u + ab[:, 1:2] * v       # (N, 3) exactly on the plane
X = X + noise_std * torch.randn(N, 1) * normal      # push off-plane along the normal

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── is the detected manifold dimension actually 2? ───────────────────────────
start = center + 0.5 * u - 0.3 * v + 1.0 * normal   # well off the plane
x1 = hop.update(start)                               # retrieve onto the manifold

evals = torch.linalg.eigvalsh(hop.hessian(x1))      # ascending
tangent_dim = hop.tangent_dim(x1)
print(f"\nHessian eigenvalues at retrieval point: {evals.numpy()}")
print("  -> two small/negative (in-plane tangent) + one near 1 (off-plane normal)")
print(f"detected tangent dim at retrieval point: {tangent_dim}  (expected 2)")

idx = torch.randperm(N)[:30]
dims_pts = Counter(hop.tangent_dim(X[i]) for i in idx)
print(f"detected tangent dim over 30 pattern points: {dict(dims_pts)}")

# ── walks on the plane ───────────────────────────────────────────────────────
heading = u + 0.4 * v                               # an in-plane heading
geo = hop.geodesic_walk(x1, step_size, steps, direction=heading)
man, man_dims = hop.manifold_walk(x1, step_size, steps, direction=heading,
                                  retract=retract, return_dims=True)
man_dim_counts = Counter(man_dims)
print(f"\nmanifold_walk per-step tangent dim: {dict(man_dim_counts)}  (expected all 2)")


def off_plane(traj: torch.Tensor) -> float:
    """Max |distance off the plane| along a trajectory."""
    return ((traj - center) @ normal).abs().max().item()


geo_off, man_off = off_plane(geo), off_plane(man)
print(f"geodesic walk : max off-plane distance {geo_off:.3e}")
print(f"manifold walk : max off-plane distance {man_off:.3e}")

stats = {
    "start": start.tolist(),
    "retrieved": x1.tolist(),
    "hessian_eigenvalues_at_retrieval": evals.tolist(),
    "tangent_dim_at_retrieval": tangent_dim,
    "tangent_dim_over_pattern_points": dict(dims_pts),
    "manifold_walk_step_dims": dict(man_dim_counts),
    "geodesic_max_off_plane": geo_off,
    "manifold_max_off_plane": man_off,
}

out_dir = run_dir("plane")
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")

# ── interactive 3-D plot: plane patch + patterns + walks ─────────────────────
g = torch.linspace(-half, half, 24)
A, B = torch.meshgrid(g, g, indexing="ij")
P = center + A.unsqueeze(-1) * u + B.unsqueeze(-1) * v   # (24, 24, 3)

fig = go.Figure()
fig.add_trace(go.Surface(
    x=P[..., 0].numpy(), y=P[..., 1].numpy(), z=P[..., 2].numpy(),
    opacity=0.25, colorscale=[[0, "cornflowerblue"], [1, "cornflowerblue"]],
    showscale=False, name="plane", hoverinfo="skip",
))
fig.add_trace(go.Scatter3d(
    x=X[:, 0].numpy(), y=X[:, 1].numpy(), z=X[:, 2].numpy(),
    mode="markers", marker=dict(size=2, color="black", opacity=0.6),
    name="patterns",
))
for label, traj, col in [("geodesic", geo, "limegreen"),
                         (f"manifold + retract={retract}", man, "orange")]:
    t = traj.numpy()
    fig.add_trace(go.Scatter3d(
        x=t[:, 0], y=t[:, 1], z=t[:, 2], mode="lines",
        line=dict(color=col, width=6), name=label,
    ))
    fig.add_trace(go.Scatter3d(
        x=[t[0, 0]], y=[t[0, 1]], z=[t[0, 2]], mode="markers",
        marker=dict(size=6, color=col, symbol="circle", line=dict(color="black", width=1)),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter3d(
        x=[t[-1, 0]], y=[t[-1, 1]], z=[t[-1, 2]], mode="markers",
        marker=dict(size=8, color=col, symbol="diamond", line=dict(color="black", width=1)),
        showlegend=False,
    ))

fig.update_layout(
    title=f"Tilted noisy plane: Hopfield walks ({mode}, β={beta})",
    scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
    width=900, height=750, legend=dict(x=0.01, y=0.99),
)
out = out_dir / "plane_3d_walks.html"
fig.write_html(str(out))
print(f"Saved {out}")
