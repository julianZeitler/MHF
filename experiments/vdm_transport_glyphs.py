"""Connection-transported VDM frame drawn as tensor-style glyphs on the plane.

Same visual language as the ``plane_tangent_field`` logs (crossed principal-axis
segments inside reference circles over the (u, v) chart), but the crosses here
are the *connection-transported frame*: both intrinsic basis vectors e1, e2 are
parallel-transported from a base point over the BFS tree (transport is linear,
so transporting the basis transports the whole frame) and drawn in chart
coordinates. On the flat plane the transported frame is genuinely parallel, so
every cross should be a rigid copy of the base cross -- in contrast to the
gauge-scrambled crosses of the raw tangent-eigenvector field in the original
``plane_tangent_field_2d.png``.

Outputs (figure + config/stats json) go to logs/<timestamp>_vdm_transport_glyphs/.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).parent.parent))
from hopfield import ModernHopfield
from vdm import VDMFrameField
from runs import run_dir, save_json
from vdm_frame_field import tilted_plane, retract_onto, grid_subsample

# ── parameters ────────────────────────────────────────────────────────────────
N = 1500
beta = 12.0
half = 2.0
noise = 0.03
k = 20
nbins = 13             # glyph grid resolution (one glyph per occupied cell)
seed = 1

config = {"N": N, "beta": beta, "half": half, "noise": noise, "k": k,
          "nbins": nbins, "seed": seed}


def main() -> None:
    torch.manual_seed(0)
    out_dir = run_dir("vdm_transport_glyphs")

    # ---- VDM frame field on the tilted plane (same setup as vdm_frame_field) --
    clean, ab, (u, v, normal) = tilted_plane(N, half=half, seed=seed)
    hop = ModernHopfield(clean, beta=beta, similarity="euclidean")
    X = retract_onto(hop, clean, noise=noise, seed=seed + 1)
    vf = VDMFrameField(hop, X, d=2, m=8, k=k)

    # ---- transport the FULL frame from the patch centre -----------------------
    # transport_field carries one intrinsic vector over the BFS tree; transport
    # is linear in v0, so doing it for e1 and e2 transports the whole frame.
    base = int((X ** 2).sum(1).argmin())
    _, P1 = vf.transport_field(base=base, v0=torch.tensor([1.0, 0.0]))
    _, P2 = vf.transport_field(base=base, v0=torch.tensor([0.0, 1.0]))

    # chart components of the two transported frame vectors
    cx = (X @ u).numpy(); cy = (X @ v).numpy()
    f1 = np.stack([(P1 @ u).numpy(), (P1 @ v).numpy()], 1)   # (n, 2)
    f2 = np.stack([(P2 @ u).numpy(), (P2 @ v).numpy()], 1)

    # parallelism diagnostics: chart angle of each transported vector should be
    # constant across the plane; orthonormality should be exact (O is orthogonal)
    a1 = np.arctan2(f1[:, 1], f1[:, 0])
    spread1 = float(np.ptp(np.unwrap(np.sort(a1))) % (2 * np.pi))
    ortho = float(np.abs((f1 * f2).sum(1)).max())
    norms = np.stack([np.linalg.norm(f1, axis=1), np.linalg.norm(f2, axis=1)])
    stats = {
        "base_index": base,
        "angle_spread_f1_rad": round(spread1, 6),
        "max_abs_dot_f1_f2": round(ortho, 6),
        "frame_norm_min": round(float(norms.min()), 6),
        "frame_norm_max": round(float(norms.max()), 6),
    }
    print("transported-frame diagnostics:", stats)

    # ---- glyph plot (plane_tangent_field / hessian-field style) ---------------
    sub = grid_subsample(cx, cy, nbins=nbins)
    cell = (cx.max() - cx.min()) / nbins
    r = 0.42 * cell                                       # glyph radius

    fig, ax = plt.subplots(figsize=(7.2, 6.8))
    ax.scatter(ab[:, 0].numpy(), ab[:, 1].numpy(), s=6, c="0.25", alpha=0.45,
               zorder=1, label="patterns")
    for i in sub:
        ax.add_patch(Circle((cx[i], cy[i]), r, fill=False, ec="0.6", lw=0.6,
                            zorder=3))
        for f, color in ((f1, "royalblue"), (f2, "crimson")):
            d = f[i] / (np.linalg.norm(f[i]) + 1e-12) * r
            ax.plot([cx[i] - d[0], cx[i] + d[0]], [cy[i] - d[1], cy[i] + d[1]],
                    color=color, lw=2.0, solid_capstyle="round", zorder=4)
    # base-point marker
    ax.scatter([cx[base]], [cy[base]], marker="*", s=160, c="gold",
               edgecolors="k", zorder=6, label="transport base")

    handles = [Line2D([0], [0], color="royalblue", lw=2.2,
                      label=r"transported $e_1$"),
               Line2D([0], [0], color="crimson", lw=2.2,
                      label=r"transported $e_2$"),
               Line2D([0], [0], marker="*", color="none", markerfacecolor="gold",
                      markeredgecolor="k", markersize=11, label="transport base")]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("plane coordinate $a$ (along $u$)")
    ax.set_ylabel("plane coordinate $b$ (along $v$)")
    ax.set_title("Connection-transported VDM frame on the plane "
                 f"(glyph style, β={beta})")
    fig.tight_layout()

    png = out_dir / "plane_transport_glyphs.png"
    fig.savefig(png, dpi=150)
    print(f"Saved {png}")
    plt.close(fig)

    save_json(config, out_dir / "config.json")
    save_json(stats, out_dir / "stats.json")


if __name__ == "__main__":
    main()
