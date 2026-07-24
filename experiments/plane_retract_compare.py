"""
Modern Hopfield experiment -- manifold_walk with vs. without retraction on the
tilted noisy plane.

Same setup as ``plane.py``: patterns are noisy samples of a square patch of a
plane with normal (1,1,1)/sqrt(3). Both walks start at the SAME point exactly
on the plane and use the same in-plane heading; the only difference is the
``retract`` predictor-corrector strength (0 vs. > 0). We compare how far each
trajectory drifts off the plane and render an interactive 3-D plot plus a
per-step off-plane distance curve.

Outputs (figures + config.json + stats.json) go to
logs/<timestamp>_plane_retract_compare/.
"""
import sys
from collections import Counter
from pathlib import Path

import torch
import matplotlib.pyplot as plt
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
retract = 0.3          # corrector strength for the retracted walk
start_ab = (-1.2, -0.8)  # starting point in plane coordinates (on the plane)
seed = 0

config = {
    "N": N, "beta": beta, "mode": mode, "half": half, "noise_std": noise_std,
    "step_size": step_size, "steps": steps, "retract": retract,
    "start_ab": list(start_ab), "seed": seed,
}

torch.manual_seed(seed)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


# ── tilted plane basis (normal not aligned with any axis) ────────────────────
normal = _unit(torch.tensor([1.0, 1.0, 1.0]))
u = _unit(torch.tensor([1.0, -1.0, 0.0]))          # in-plane basis vector 1
v = _unit(torch.linalg.cross(normal, u))           # in-plane basis vector 2
center = torch.tensor([0.0, 0.0, 0.0])
config["plane"] = {"normal": normal.tolist(), "u": u.tolist(), "v": v.tolist(),
                   "center": center.tolist()}

# ── noisy samples from the square patch ──────────────────────────────────────
ab = (torch.rand(N, 2) * 2 - 1) * half             # plane coordinates (N, 2)
X = center + ab[:, 0:1] * u + ab[:, 1:2] * v       # (N, 3) exactly on the plane
X = X + noise_std * torch.randn(N, 1) * normal      # push off-plane along the normal

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── same on-plane start, same heading; only `retract` differs ────────────────
x0 = center + start_ab[0] * u + start_ab[1] * v     # exactly on the plane
heading = u + 0.4 * v                               # an in-plane heading
print(f"start (on plane) = {x0.numpy().round(3)}   heading = in-plane u + 0.4 v")

walks = {}
for name, r in [("no retraction", 0.0), (f"retract={retract}", retract)]:
    traj, dims = hop.manifold_walk(x0, step_size, steps, direction=heading,
                                   retract=r, return_dims=True)
    walks[name] = traj
    print(f"{name:>14}: per-step tangent dim {dict(Counter(dims))}  "
          f"({len(traj) - 1} steps taken)")


def off_plane(traj: torch.Tensor) -> torch.Tensor:
    """Signed distance off the plane at every point of a trajectory."""
    return (traj - center) @ normal


stats = {"start": x0.tolist()}
for name, traj in walks.items():
    d = off_plane(traj)
    stats[name] = {
        "steps_taken": len(traj) - 1,
        "end": traj[-1].tolist(),
        "max_abs_off_plane": d.abs().max().item(),
        "final_off_plane": d[-1].item(),
        "path_length": (traj[1:] - traj[:-1]).norm(dim=1).sum().item(),
    }
    print(f"{name:>14}: max |off-plane| {d.abs().max().item():.3e}   "
          f"final off-plane {d[-1].item():+.3e}")

out_dir = run_dir("plane_retract_compare")
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")

# ── off-plane distance per step ───────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(7.0, 4.2))
for (name, traj), col in zip(walks.items(), ["limegreen", "orange"]):
    ax.plot(off_plane(traj).abs().numpy(), color=col, lw=1.8, label=name)
ax.axhline(noise_std, color="0.5", ls="--", lw=1.0, label=f"pattern noise σ={noise_std}")
ax.set_xlabel("step")
ax.set_ylabel("|off-plane distance|")
ax.set_yscale("log")
ax.set_title(f"manifold_walk drift off the plane (β={beta}, step={step_size})")
ax.legend(fontsize=9)
fig2.tight_layout()
png = out_dir / "off_plane_distance.png"
fig2.savefig(png, dpi=150)
print(f"Saved {png}")

# ── interactive 3-D plot: plane patch + patterns + both walks ─────────────────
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
for (name, traj), col in zip(walks.items(), ["limegreen", "orange"]):
    t = traj.numpy()
    fig.add_trace(go.Scatter3d(
        x=t[:, 0], y=t[:, 1], z=t[:, 2], mode="lines",
        line=dict(color=col, width=6), name=name,
    ))
    fig.add_trace(go.Scatter3d(
        x=[t[-1, 0]], y=[t[-1, 1]], z=[t[-1, 2]], mode="markers",
        marker=dict(size=8, color=col, symbol="diamond", line=dict(color="black", width=1)),
        showlegend=False,
    ))
fig.add_trace(go.Scatter3d(
    x=[x0[0].item()], y=[x0[1].item()], z=[x0[2].item()], mode="markers",
    marker=dict(size=7, color="white", symbol="circle", line=dict(color="black", width=2)),
    name="shared start",
))

fig.update_layout(
    title=f"manifold_walk with vs. without retraction ({mode}, β={beta})",
    scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
    width=900, height=750, legend=dict(x=0.01, y=0.99),
)
out = out_dir / "plane_retract_compare_3d.html"
fig.write_html(str(out))
print(f"Saved {out}")
