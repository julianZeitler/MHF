"""
Modern Hopfield Network experiment — on-manifold walks on a circle.

After one retrieval step onto the circle, walk along it two ways:
  geodesic_walk  — step orthogonal to the energy gradient (level-set tangent).
  manifold_walk  — step through the Hessian's tangent eigenspace, with optional
                   retraction back onto the manifold.

The circle is a 1-D manifold in 2-D, so both walks should trace the ring.
Outputs (figure + config.json + stats.json) go to logs/<timestamp>_walks/.
"""
import sys
import torch
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json
from visualization import plot_walks

# ── parameters ──────────────────────────────────────────────────────────────
N = 180
beta = 3.0
r = 2.0
center = (1.0, 2.0)
mode = "euclidean"     # "dot" or "euclidean"
noise_std = 0.12       # radial jitter on the patterns (noisy circle)
step_size = 0.15
steps = 90             # circumference is 2*pi*r ≈ 12.6, so ~one full loop
retract = 0.3          # predictor-corrector strength for manifold_walk
seed = 0

config = {
    "N": N, "beta": beta, "r": r, "center": list(center), "mode": mode,
    "noise_std": noise_std, "step_size": step_size, "steps": steps,
    "retract": retract, "seed": seed,
}

# ── sample patterns on a noisy circle ────────────────────────────────────────
torch.manual_seed(seed)
cx, cy = center
theta_vals = torch.linspace(0, 2 * np.pi, N + 1)[:-1]
radii = r + noise_std * torch.randn(N)
X = torch.stack([cx + radii * torch.cos(theta_vals),
                 cy + radii * torch.sin(theta_vals)], dim=1)  # (N, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── one retrieval step onto the manifold, then walk ──────────────────────────
xi_start = torch.tensor([cx + 0.6, cy + 0.4], dtype=torch.float32)  # off the circle
x1 = hop.update(xi_start)
tangent_dim = hop.tangent_dim(x1)
print(f"start {xi_start.numpy()} -> retrieved {x1.numpy()}")
# A clean circle is 1-D; radial noise thickens it into an annulus, so the
# auto-detected tangent dim can read 2 (raise tangent_dim's threshold to recover 1).
print(f"tangent dim at retrieval point: {tangent_dim} (noisy circle)")

geo = hop.geodesic_walk(x1, step_size, steps)
man = hop.manifold_walk(x1, step_size, steps, retract=0.0)
man_r = hop.manifold_walk(x1, step_size, steps, retract=retract)

walk_stats = {}
for name, traj in [("geodesic", geo), ("manifold", man), (f"manifold+retract({retract})", man_r)]:
    drift = max(abs((p - torch.tensor([cx, cy])).norm().item() - r) for p in traj)
    print(f"{name:24s}: {len(traj)-1} steps, max |dist-to-center - r| = {drift:.3e}")
    walk_stats[name] = {"steps": len(traj) - 1, "max_radial_drift": drift}

stats = {
    "start": xi_start.tolist(),
    "retrieved": x1.tolist(),
    "tangent_dim_at_retrieval": tangent_dim,
    "walks": walk_stats,
}

# ── outputs -> logs/<timestamp>_walks/ ───────────────────────────────────────
out_dir = run_dir("walks")
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")

pad = r * 0.8
lim_x = (cx - r - pad, cx + r + pad)
lim_y = (cy - r - pad, cy + r + pad)
plot_walks(
    X, beta,
    walks=[
        ("geodesic", geo, "tab:green"),
        ("manifold", man, "tab:purple"),
        (f"manifold + retract={retract}", man_r, "tab:orange"),
    ],
    xlim=lim_x, ylim=lim_y,
    save_path=str(out_dir / "circle_walks.png"),
    mode=mode,
    connect_patterns=False,
    title=f"On-manifold walks on the circle ({mode}, β={beta})",
)
