"""
Modern Hopfield Network experiment -- two parallel lines.

Patterns sample two horizontal lines at y = +-h over x in [-L, L]. This gives a
genuine manifold direction (ALONG the lines) together with a saddle direction
(ACROSS the gap between them). On the midline the energy Hessian has:
  - one flat/positive eigenvalue ALONG the lines  (the real tangent), and
  - one NEGATIVE eigenvalue ACROSS the gap once beta*h^2 > 1 (a ridge/saddle
    that points off the manifold).

Two manifold walks from the same midline start show what the negative eigenvalue
does to a walk:
  * flattest eigenvector (which here IS the negative one) leaves the midline and
    dives across the gap toward a line;
  * skip_negative=True (nonnegative directions only) follows the genuine manifold
    direction and runs the length of the lines.

Figures:
  parallel_lines_walks.png         -- the two walks + both eigenvectors at the start
  parallel_lines_tangent_field.png -- field of the flattest-eigenvector directions,
                                       colored by sign, longer where flatter.
Outputs (+ config.json / stats.json) go to logs/<timestamp>_parallel_lines/.
"""
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield
from runs import run_dir, save_json
from visualization import (plot_energy_cross_section, plot_hessian_field,
                           plot_tangent_field, plot_walks)

# ── parameters ───────────────────────────────────────────────────────────────
h = 1.5             # half-gap between the two lines
L = 3.0             # lines span x in [-L, L]
n = 80              # patterns per line
beta = 8.0          # beta*h^2 = 18 >> 1 -> strongly negative across-gap curvature
mode = "euclidean"
start = (-2.5, 0.0)  # on the midline between the lines
step_size = 0.25
steps = 30
seed = 0

config = {"h": h, "L": L, "n": n, "beta": beta, "mode": mode,
          "start": list(start), "step_size": step_size, "steps": steps, "seed": seed}

# ── sample two parallel lines ────────────────────────────────────────────────
torch.manual_seed(seed)
xs_line = torch.linspace(-L, L, n)
top = torch.stack([xs_line, torch.full_like(xs_line, h)], dim=1)
bot = torch.stack([xs_line, torch.full_like(xs_line, -h)], dim=1)
X = torch.cat([top, bot], dim=0)                     # (2n, 2)

hop = ModernHopfield(X, beta=beta, similarity=mode)

# ── eigenstructure at the start point ────────────────────────────────────────
S = torch.tensor(start, dtype=torch.float64)
evals, evecs = torch.linalg.eigh(hop.hessian(S))     # ascending
neg_vec = evecs[:, 0]
neg_vec = neg_vec * torch.sign(neg_vec[1] + 1e-12)   # orient +y (across gap)
nonneg_idx = int((evals >= 0).nonzero()[0])
pos_vec = evecs[:, nonneg_idx]
pos_vec = pos_vec * torch.sign(pos_vec[0] + 1e-12)   # orient +x (along lines)
print(f"eigenvalues at start {S.tolist()}: {evals.numpy().round(4)}  (beta*h^2={beta*h*h:.1f})")
print(f"  across-gap  (lambda={evals[0]:+.3f}): {neg_vec.numpy().round(3)}")
print(f"  along-lines (lambda={evals[nonneg_idx]:+.3f}): {pos_vec.numpy().round(3)}")

# ── two walks: with vs without the negative-curvature direction ──────────────
# incl: follows the flattest eigenvector each step (here the negative across-gap
#   one), so it rolls off the midline ridge, down onto a line, then along it.
# nonneg: skip_negative drops the across-gap saddle, leaving only the marginal
#   along-line tangent, so it stays on the midline running parallel to the lines.
walk_incl = hop.manifold_walk(S, step_size, steps, k=1, retract=0.0,
                              direction=None, skip_negative=False)
walk_nonneg = hop.manifold_walk(S, step_size, steps, k=1, retract=0.0,
                                direction=pos_vec, skip_negative=True, neg_tol=1e-4)

walk_stats = {}
for name, traj in [("flattest_incl_negative", walk_incl), ("nonnegative_only", walk_nonneg)]:
    E = torch.stack([hop.energy(p) for p in traj])
    walk_stats[name] = {"end": traj[-1].tolist(),
                        "x_range": [traj[:, 0].min().item(), traj[:, 0].max().item()],
                        "y_range": [traj[:, 1].min().item(), traj[:, 1].max().item()],
                        "energy_start": E[0].item(), "energy_end": E[-1].item()}
    print(f"{name:24s}: end={traj[-1].numpy().round(3)}  "
          f"y in [{traj[:, 1].min():.2f}, {traj[:, 1].max():.2f}]  "
          f"E {E[0]:.3f}->{E[-1]:.3f}")

stats = {"eigenvalues_at_start": evals.tolist(),
         "across_gap_eigvec": neg_vec.tolist(),
         "along_lines_eigvec": pos_vec.tolist(),
         "walks": walk_stats}

# ── outputs -> logs/<timestamp>_parallel_lines/ ──────────────────────────────
out_dir = run_dir("parallel_lines")
save_json(config, out_dir / "config.json")
save_json(stats, out_dir / "stats.json")

# frame that shows every pattern and both walk endpoints
xlim = (-3.7, 3.7)
ylim = (-2.4, 2.4)
sc = 0.5   # eigenvector half-length (short direction indicators)

plot_walks(
    X, beta,
    walks=[("walk: flattest eigvec (incl. λ<0)", walk_incl, "tab:purple"),
           ("walk: nonnegative dirs only", walk_nonneg, "darkorange")],
    xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "parallel_lines_walks.png"),
    mode=mode, connect_patterns=False, step_markers=True, legend_loc="upper right",
    arrows=[(S, sc * neg_vec, "crimson", r"$\nabla^2E$ eigvec  λ<0 (across gap)"),
            (S, sc * pos_vec, "limegreen", r"$\nabla^2E$ eigvec  λ≈0 (along lines)")],
    title=f"Two parallel lines: manifold vs saddle (β={beta}, β·h²={beta * h * h:.0f})",
)

plot_tangent_field(
    hop, xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "parallel_lines_tangent_field.png"),
    grid=20, connect_patterns=False,
    title=f"Hessian eigenvector field on two parallel lines (β={beta})",
)

plot_hessian_field(
    hop, xlim=xlim, ylim=ylim,
    save_path=str(out_dir / "parallel_lines_hessian_field.png"),
    bg_grid=100, glyph_grid=17,
    title=f"Hessian tensor field on two parallel lines (β={beta})",
)

# vertical cut across the gap at xi_1 = 0: inverted-U with a min at each line and
# a concave ridge (shaded) around the midline.
plot_energy_cross_section(
    hop, p0=(0.0, ylim[0]), p1=(0.0, ylim[1]), coord=1,
    save_path=str(out_dir / "parallel_lines_cross_section.png"),
    marks=[(-h, "line"), (0.0, "ridge"), (h, "line")],
    title=f"Vertical energy cross-section across the gap at ξ₁=0 (β={beta})",
)
