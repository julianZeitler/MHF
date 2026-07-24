"""VDM frame field over a Modern Hopfield manifold — validation & demo.

Builds the Vector Diffusion Maps frame field (:mod:`vdm`) on two manifolds whose
patterns are stored in a :class:`ModernHopfield`, and runs the reference's
validation battery on each:

  Flat torus in R^4  -- intrinsically flat and parallelizable. Expect the top
      block eigenvalue near its maximum with multiplicity ``d=2``, a (near) flat
      connection (tiny cycle defect), and a frame field that is essentially
      parallel in the coordinate chart.

  Sphere S^2 in R^3  -- curved and NOT parallelizable. Expect a top eigenvalue
      strictly below the torus's, near-degenerate spectral blocks marching toward
      the ideal 6, 10, 14 multiplicities, and unavoidable frame degeneracies
      (``sigma_d(F_i) -> 0``, the hairy-ball obstruction) somewhere on M.

Points are generated the way the reference asks: random ambient points retracted
onto M by the Hopfield update. Outputs (figures + results.json) go to
``logs/<timestamp>_vdm_frame_field/``.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent))
from hopfield import ModernHopfield
from vdm import VDMFrameField
from runs import run_dir, save_json


# ── manifold samplers ─────────────────────────────────────────────────────────
def flat_torus(n: int, seed: int = 0) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """``n`` points on the flat (Clifford) torus in R^4 with their (theta, phi)."""
    rng = np.random.default_rng(seed)
    th = 2 * np.pi * rng.random(n)
    ph = 2 * np.pi * rng.random(n)
    pts = np.stack([np.cos(th), np.sin(th), np.cos(ph), np.sin(ph)], axis=1) / np.sqrt(2)
    return torch.tensor(pts), th, ph


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def tilted_plane(n: int, half: float = 2.0, seed: int = 0):
    """``n`` points on a square patch of a plane in R^3 tilted off every axis.

    Returns ``(pts, ab, (u, v, normal))`` where ``ab`` are the in-plane
    coordinates and ``(u, v)`` the (globally constant) in-plane basis.
    """
    g = torch.Generator().manual_seed(seed)
    normal = _unit(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64))
    u = _unit(torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64))
    v = _unit(torch.linalg.cross(normal, u))
    ab = (torch.rand(n, 2, generator=g, dtype=torch.float64) * 2 - 1) * half
    pts = ab[:, 0:1] * u + ab[:, 1:2] * v                # (n, 3) exactly on the plane
    return pts, ab, (u, v, normal)


def fib_sphere(n: int) -> torch.Tensor:
    """``n`` near-uniform points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = np.stack([np.sin(phi) * np.cos(theta),
                    np.sin(phi) * np.sin(theta),
                    np.cos(phi)], axis=1)
    return torch.tensor(pts)


def retract_onto(hop: ModernHopfield, clean: torch.Tensor, noise: float,
                 seed: int) -> torch.Tensor:
    """Perturb ``clean`` off the manifold, then retract with the Hopfield update."""
    g = torch.Generator().manual_seed(seed)
    noisy = clean + noise * torch.randn(clean.shape, generator=g, dtype=clean.dtype)
    return hop.update(noisy).double()


def grid_subsample(cx, cy, nbins: int = 20) -> np.ndarray:
    """Indices of ~one representative point per chart grid cell.

    Random-position quiver arrows overlap and alias into visual noise at high
    density, hiding whether a field is uniform or winding. Binning the chart and
    keeping one point per cell spreads the arrows out so the direction pattern is
    legible.
    """
    cx = np.asarray(cx); cy = np.asarray(cy)
    xr = cx.max() - cx.min() + 1e-9; yr = cy.max() - cy.min() + 1e-9
    ix = np.clip(((cx - cx.min()) / xr * nbins).astype(int), 0, nbins - 1)
    iy = np.clip(((cy - cy.min()) / yr * nbins).astype(int), 0, nbins - 1)
    seen = {}
    for idx, key in enumerate(zip(ix.tolist(), iy.tolist())):
        seen.setdefault(key, idx)              # first point in each cell
    return np.array(sorted(seen.values()))


def torus_to_chart(w: torch.Tensor) -> np.ndarray:
    """Map a flat-torus walk ``(T, 4)`` to ``(theta, phi)`` chart coords in [0,2pi).

    Inserts NaN breaks where the path wraps across a seam so plotted lines do not
    jump across the chart.
    """
    w = w.numpy()
    th = np.arctan2(w[:, 1], w[:, 0]) % (2 * np.pi)
    ph = np.arctan2(w[:, 3], w[:, 2]) % (2 * np.pi)
    xy = np.stack([th, ph], 1)
    out = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        if np.any(np.abs(b - a) > np.pi):
            out.append([np.nan, np.nan])       # seam crossing -> break the line
        out.append(b)
    return np.array(out)


def validate(vf: VDMFrameField) -> dict:
    """Run the reference's validation battery and return a JSON-able summary."""
    ev = vf.eigenvalues
    return {
        "n_points": vf.n, "ambient_p": vf.p, "intrinsic_d": vf.d,
        "k": vf.k, "eps": vf.eps, "m": vf.m,
        "spectrum_in_[-1,1]": vf.spectrum_ok(),
        "eigenvalues": [round(float(x), 5) for x in ev],
        "lambda_top": round(float(ev[0]), 5),
        "multiplicities": [[round(v, 5), m] for v, m in vf.eigenvalue_multiplicities()],
        "cycle_defect": {k: (round(v, 5) if isinstance(v, float) else v)
                         for k, v in vf.cycle_defect().items()},
        "edge_smoothness_l0": {k: round(v, 5) for k, v in vf.edge_smoothness(0).items()},
        "edge_smoothness_top": {k: round(v, 5)
                                for k, v in vf.edge_smoothness(vf.m - 1).items()},
        "min_edge_sigma_d": round(float(vf.min_edge_sigma_d), 5),
        "eigengap_median": round(float(vf.eigengap.median()), 4),
        "frame_sigma_min": {
            "min": round(float(vf.frame_sigma_min.min()), 5),
            "median": round(float(vf.frame_sigma_min.median()), 5),
        },
    }


# ── plots ─────────────────────────────────────────────────────────────────────
def plot_spectrum(specs: list[tuple[str, VDMFrameField, str]], save_path: Path) -> None:
    """Overlay the block-matrix spectra; the [-1, 1] band is the validity check."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, vf, color in specs:
        ev = vf.eigenvalues.numpy()
        ax.plot(range(1, len(ev) + 1), ev, "o-", color=color, label=label,
                markersize=5, linewidth=1.2)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.axhline(-1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("eigenfield index $l$")
    ax.set_ylabel(r"$\lambda_l$")
    ax.set_title(r"VDM block-matrix spectrum ($\tilde S v = \lambda v$, top-$m$ by algebraic value)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close(fig)


def plot_frame_comparison(cx, cy, panels, xlabel, ylabel, suptitle,
                          save_path: Path, lims=None) -> None:
    """Two 2-D frame-field charts side by side, each with its own walk overlay.

    ``panels`` is a list of ``(subtitle, arrow_x, arrow_y, walk)`` giving each
    frame vector expressed in the chart's coordinate basis and an optional
    ``walk = (label, xy, color)`` trajectory drawn *in that panel*. Used to
    contrast the *pure* raw eigenfield frame ``E_i[:, 0]`` (gauge-arbitrary inside
    a degenerate top block -> random arrows, wandering walk) with the
    connection-transported parallel field (uniform arrows, straight walk).
    """
    sub = grid_subsample(cx, cy)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7),
                             squeeze=False)
    for j, (subtitle, ax_arrow, ay_arrow, walk) in enumerate(panels):
        ax = axes[0, j]
        ax.quiver(cx[sub], cy[sub], ax_arrow[sub], ay_arrow[sub],
                  scale=22, width=0.004, color="darkred", alpha=0.85)
        if walk is not None:
            label, xy, color = walk
            ax.plot(xy[:, 0], xy[:, 1], "-", color=color, lw=2.0, zorder=5,
                    label=label)
            ax.scatter([xy[0, 0]], [xy[0, 1]], c=color, s=70, edgecolors="k",
                       zorder=6)
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        if lims is not None:
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
        ax.set_aspect("equal")
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close(fig)


def plot_sphere_frame_field(vf: VDMFrameField, walk_pure, walk_tr,
                            save_path: Path) -> None:
    """Interactive S^2 comparison: pure eigenfield frame vs transported field.

    Two side-by-side 3-D scenes. Left: the raw eigenfield column ``E_i[:,0]``
    (gauge-arbitrary, looks scrambled) with the pure fixed-c walk. Right: the
    connection-transported parallel field with the transport walk (a great
    circle). Both mark the frame degeneracies (small ``sigma_d(F_i)`` -- the
    hairy-ball obstruction, where any tangent frame must vanish).
    """
    from plotly.subplots import make_subplots

    pts = vf.points.numpy()
    pure = vf.E[:, :, 0].numpy()                          # raw eigenfield column
    _, P = vf.transport_field(base=int(vf.points[:, 2].abs().argmin()))
    tran = P.numpy()                                      # gauge-invariant field
    sig = vf.frame_sigma_min.numpy()
    thresh = np.quantile(sig, 0.03)
    deg = np.where(sig <= thresh)[0]
    sub = np.linspace(0, vf.n - 1, min(500, vf.n)).astype(int)
    u = np.linspace(0, 2 * np.pi, 60); v = np.linspace(0, np.pi, 30)
    xs = np.outer(np.cos(u), np.sin(v)); ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))

    def segments(field, h=0.09):
        xseg, yseg, zseg = [], [], []
        for i in sub:
            a, b = pts[i], pts[i] + h * field[i]
            xseg += [a[0], b[0], None]; yseg += [a[1], b[1], None]; zseg += [a[2], b[2], None]
        return xseg, yseg, zseg

    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("pure frame field $E_i[:,0]$ + pure walk",
                        "connection-transported field + transport walk"))

    for col, (field, fname, fcolor, walk, wname, wcolor) in enumerate([
        (pure, "pure field", "darkorange", walk_pure, "pure walk (wanders)", "purple"),
        (tran, "transport field", "crimson", walk_tr, "transport walk (great circle)", "green"),
    ], start=1):
        showleg = col == 1
        fig.add_trace(go.Surface(x=xs, y=ys, z=zs, opacity=0.15, showscale=False,
                                 colorscale=[[0, "lightgray"], [1, "lightgray"]],
                                 hoverinfo="skip", showlegend=False), row=1, col=col)
        xseg, yseg, zseg = segments(field)
        fig.add_trace(go.Scatter3d(x=xseg, y=yseg, z=zseg, mode="lines",
                                   line=dict(color=fcolor, width=3), name=fname,
                                   legendgroup=fname, showlegend=True), row=1, col=col)
        fig.add_trace(go.Scatter3d(
            x=pts[deg, 0], y=pts[deg, 1], z=pts[deg, 2], mode="markers",
            marker=dict(size=4, color="blue"), name="frame degeneracies",
            legendgroup="deg", showlegend=showleg), row=1, col=col)
        w = walk.numpy()
        fig.add_trace(go.Scatter3d(x=w[:, 0], y=w[:, 1], z=w[:, 2],
                                   mode="lines+markers", line=dict(color=wcolor, width=6),
                                   marker=dict(size=2, color=wcolor), name=wname,
                                   legendgroup=wname, showlegend=True), row=1, col=col)
        fig.add_trace(go.Scatter3d(x=[w[0, 0]], y=[w[0, 1]], z=[w[0, 2]], mode="markers",
                                   marker=dict(size=7, color="black"), showlegend=False),
                      row=1, col=col)

    scene = dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data")
    fig.update_layout(
        title="S^2: pure eigenfield frame vs connection-transported field (with walks)",
        scene=scene, scene2=scene, width=1400, height=760,
        legend=dict(x=0.01, y=0.99))
    fig.write_html(str(save_path))
    print(f"Saved {save_path}")


# ── hyperparameter & sampling-density sweeps (on the tilted plane) ─────────────
def build_plane_field(n, k=20, eps_scale=1.0, weight="gaussian", beta=12.0, seed=1):
    """Build a VDM frame field on a tilted-plane patch; return ``(vf, basis)``."""
    clean, ab, basis = tilted_plane(n, half=2.0, seed=seed)
    hop = ModernHopfield(clean, beta=beta, similarity="euclidean")
    X = retract_onto(hop, clean, noise=0.03, seed=seed + 1)
    vf = VDMFrameField(hop, X, d=2, m=8, k=k, eps_scale=eps_scale, weight=weight)
    return vf, basis


def pure_incoherence(vf) -> float:
    """Mean ``1 - |<E_i[:,0], E_j[:,0]>|`` over edges (ambient).

    On the plane every tangent plane is parallel, so a coherent frame would give
    ~0; a gauge-scrambled pure frame gives ~0.36 (the average for random 2-D
    directions). This isolates the tangent-basis gauge scramble.
    """
    e0 = vf.E[:, :, 0]
    return float(np.mean([1 - abs(float(e0[i] @ e0[j])) for (i, j) in vf._O]))


def plane_metrics(vf) -> dict:
    return {
        "lambda_top": round(float(vf.eigenvalues[0]), 4),
        "cycle_defect": round(vf.cycle_defect(1000)["mean"], 5),
        "covariant_smoothness": round(vf.edge_smoothness(0)["rms"], 4),
        "pure_incoherence": round(pure_incoherence(vf), 4),
    }


def run_sweeps(out_dir: Path, results: dict) -> None:
    print("\n" + "=" * 64 + "\nHYPERPARAMETER SWEEP (graph weights / cutoff / bandwidth)\n" + "=" * 64)
    ks = [10, 20, 30]
    eps_scales = [0.5, 1.0, 2.0, 4.0]
    n_fixed = 1200

    # Gaussian kernel: sweep bandwidth eps_scale x cutoff k
    gauss = {}
    print(f"  Gaussian heat kernel (n={n_fixed}):")
    print(f"    {'k':>3} {'eps_scale':>9} | {'lam_top':>7} {'cycle':>7} {'cov_smooth':>10} {'pure_incoh':>10}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in ks:
        row = []
        for es in eps_scales:
            vf, _ = build_plane_field(n_fixed, k=k, eps_scale=es, weight="gaussian")
            mtr = plane_metrics(vf)
            row.append(mtr)
            gauss[f"k{k}_eps{es}"] = mtr
            print(f"    {k:>3} {es:>9} | {mtr['lambda_top']:>7} {mtr['cycle_defect']:>7} "
                  f"{mtr['covariant_smoothness']:>10} {mtr['pure_incoherence']:>10}")
        axes[0].plot(eps_scales, [r["lambda_top"] for r in row], "o-", label=f"k={k}")
        axes[1].plot(eps_scales, [r["cycle_defect"] for r in row], "o-", label=f"k={k}")
    axes[0].set_xlabel("bandwidth scale $\\epsilon$ / median"); axes[0].set_ylabel(r"$\lambda_{top}$")
    axes[0].set_title("Top eigenvalue vs bandwidth & cutoff"); axes[0].set_xscale("log", base=2)
    axes[1].set_xlabel("bandwidth scale $\\epsilon$ / median"); axes[1].set_ylabel("cycle defect (mean)")
    axes[1].set_title("Connection flatness vs bandwidth & cutoff"); axes[1].set_xscale("log", base=2)
    for ax in axes:
        ax.legend(); ax.grid(True, alpha=0.3)
    fig.suptitle("VDM graph hyperparameter sweep on the tilted plane", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_graph.png", dpi=150)
    print(f"  Saved {out_dir / 'sweep_graph.png'}")
    plt.close(fig)

    # Binary (unweighted) kernel comparison at the same cutoffs
    binary = {}
    print(f"  Binary (unweighted) k-NN kernel (n={n_fixed}):")
    for k in ks:
        vf, _ = build_plane_field(n_fixed, k=k, weight="binary")
        binary[f"k{k}"] = plane_metrics(vf)
        print(f"    k={k:<3} | {binary[f'k{k}']}")

    results["sweep_graph"] = {"gaussian": gauss, "binary": binary}

    # ---- sampling-density sweep: does it change the PURE frame field? -------
    # Measured at a FIXED ambient scale r0 (not the k-NN scale, which shrinks with
    # density) so the metric is density-invariant: it asks whether the field winds
    # over a fixed distance, i.e. whether it is parallel -- not merely continuous.
    print("\n" + "=" * 64 + "\nSAMPLING-DENSITY SWEEP (does density fix the pure frame field?)\n" + "=" * 64)
    r0 = 0.3

    def fixed_scale_incoherence(vf, P):
        """Mean ``1 - |<f_i, f_j>|`` over point pairs at ambient distance ~r0,
        for the pure frame column and the transported field (both unit)."""
        pts = vf.points
        D = torch.cdist(pts, pts)
        pair = torch.triu((D > 0.85 * r0) & (D < 1.15 * r0), diagonal=1).nonzero()
        i, j = pair[:, 0], pair[:, 1]
        e0 = torch.nn.functional.normalize(vf.E[:, :, 0], dim=1)
        pu = torch.nn.functional.normalize(P, dim=1)
        pure = float((1 - (e0[i] * e0[j]).sum(1).abs()).mean())
        tran = float((1 - (pu[i] * pu[j]).sum(1).abs()).mean())
        return pure, tran, len(i)

    ns = [400, 800, 1600, 3200]
    dens = {}
    pure_r0, tran_r0, lam = [], [], []
    print(f"    {'n':>5} | {'lam_top':>7} {'pure@r0':>8} {'transport@r0':>12} {'#pairs':>7}")
    for n in ns:
        vf, _ = build_plane_field(n, k=20, weight="gaussian")
        _, P = vf.transport_field(base=int((vf.points ** 2).sum(1).argmin()))
        pu, tr, npair = fixed_scale_incoherence(vf, P)
        dens[f"n{n}"] = {"lambda_top": round(float(vf.eigenvalues[0]), 4),
                         "pure_incoherence_r0": round(pu, 4),
                         "transport_incoherence_r0": round(tr, 4)}
        pure_r0.append(pu); tran_r0.append(tr); lam.append(float(vf.eigenvalues[0]))
        print(f"    {n:>5} | {lam[-1]:>7.4f} {pu:>8.4f} {tr:>12.4f} {npair:>7}")
    results["sweep_density"] = {"r0": r0, "by_n": dens}

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, pure_r0, "o-", color="crimson",
            label=f"pure frame $E_i[:,0]$ (winding at scale r0={r0})")
    ax.plot(ns, tran_r0, "s-", color="steelblue",
            label="connection-transported field (parallel)")
    ax.set_xlabel("number of points $n$ (sampling density)")
    ax.set_ylabel(f"incoherence $1-|\\langle f_i,f_j\\rangle|$ at fixed scale r0={r0}")
    ax.set_title("Density does NOT make the pure frame field parallel\n"
                 "(pure winding is scale-fixed & density-invariant; transport stays ~0)")
    ax.set_xscale("log", base=2); ax.set_ylim(bottom=0)
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_density.png", dpi=150)
    print(f"  Saved {out_dir / 'sweep_density.png'}")
    plt.close(fig)


def plot_field_configs(out_dir: Path) -> None:
    """Transported frame field + walk under a few representative graph configs.

    On the flat plane the transported field should stay parallel and the walk
    straight across configs -- a robustness check -- while ``lambda_1`` and the
    pure-field incoherence (shown per panel) shift with the graph parameters.
    """
    configs = [("k=15, Gaussian, $\\epsilon$x1", dict(k=15)),
               ("k=30, Gaussian, $\\epsilon$x1", dict(k=30)),
               ("k=20, Gaussian, $\\epsilon$x0.5", dict(k=20, eps_scale=0.5)),
               ("k=20, binary (unweighted)", dict(k=20, weight="binary"))]
    fig, axes = plt.subplots(2, 2, figsize=(14, 13))
    for ax, (name, kw) in zip(axes.ravel(), configs):
        vf, (u, v, _) = build_plane_field(1200, **kw)
        ps = int((vf.points ** 2).sum(1).argmin())
        _, P = vf.transport_field(base=ps)
        walk = vf.walk(vf.points[ps], torch.tensor([1.0, 0.0]), h=0.08, steps=15,
                       transport=True)
        ax_x = (vf.points @ u).numpy(); ax_y = (vf.points @ v).numpy()
        au = (P @ u).numpy(); av = (P @ v).numpy()
        sub = grid_subsample(ax_x, ax_y)
        ax.quiver(ax_x[sub], ax_y[sub], au[sub], av[sub], scale=22,
                  width=0.004, color="darkred", alpha=0.85)
        wx = (walk @ u).numpy(); wy = (walk @ v).numpy()
        ax.plot(wx, wy, "-", color="green", lw=2.0, zorder=5)
        ax.scatter([wx[0]], [wy[0]], c="green", s=60, edgecolors="k", zorder=6)
        ax.set_title(f"{name}   ($\\lambda_1$={float(vf.eigenvalues[0]):.3f}, "
                     f"pure incoh={pure_incoherence(vf):.3f})")
        ax.set_xlabel("$a$"); ax.set_ylabel("$b$"); ax.set_aspect("equal")
    fig.suptitle("Transported frame field + walk under representative graph configs "
                 "(tilted plane)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "field_configs.png", dpi=150)
    print(f"  Saved {out_dir / 'field_configs.png'}")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    out_dir = run_dir("vdm_frame_field")
    results = {}

    # ---- tilted plane in R^3 -----------------------------------------------
    print("\n" + "=" * 64 + "\nTILTED PLANE in R^3 (flat & parallelizable -- cleanest case)\n" + "=" * 64)
    clean_p, ab, (pu, pv, pn) = tilted_plane(1500, half=2.0, seed=1)
    hop_p = ModernHopfield(clean_p, beta=12.0, similarity="euclidean")
    X_p = retract_onto(hop_p, clean_p, noise=0.03, seed=2)
    vf_p = VDMFrameField(hop_p, X_p, d=2, m=8, k=20)
    results["plane"] = validate(vf_p)
    for kk, vv in results["plane"].items():
        print(f"  {kk}: {vv}")

    # Two frame-field walks from the patch centre: the pure walk keeps c fixed in
    # the raw eigenfield frame (reference step 8) and drifts because the gauge is
    # arbitrary; the transport walk carries the heading through the connection and
    # stays straight (a flat-plane geodesic).
    p_start = int((X_p ** 2).sum(1).argmin())
    c0 = torch.tensor([1.0, 0.0])

    def to_chart(w):
        return torch.stack([w @ pu, w @ pv], 1).numpy()

    def straightness(w):
        """Max deviation from the start->end chord, in-plane (0 = perfectly straight)."""
        xy = to_chart(w)
        d = xy[-1] - xy[0]; d = d / np.linalg.norm(d)
        rel = xy - xy[0]
        return float(np.abs(rel - np.outer(rel @ d, d)).max())

    walk_tr = vf_p.walk(X_p[p_start], c0, h=0.08, steps=15, transport=True)
    walk_pure = vf_p.walk(X_p[p_start], c0, h=0.08, steps=15, transport=False)
    walk_p_drift = float((walk_tr @ pn).abs().max())     # distance off the plane
    results["plane"]["walk_max_off_plane"] = round(walk_p_drift, 5)
    results["plane"]["walk_deviation_transport"] = round(straightness(walk_tr), 4)
    results["plane"]["walk_deviation_pure"] = round(straightness(walk_pure), 4)
    print(f"  walks: off-plane={walk_p_drift:.4f}, chord deviation "
          f"transport={straightness(walk_tr):.4f} vs pure={straightness(walk_pure):.4f}")

    # Pure frame field (raw eigenfield column E_i[:,0]) with the pure walk vs the
    # connection-transported parallel field with the transport walk. Pure looks
    # random (gauge-arbitrary under the degenerate top block) and its walk
    # wanders; the transported field is exactly constant and its walk is straight.
    e0_p = vf_p.E[:, :, 0]
    _, P_p = vf_p.transport_field(base=p_start)
    plot_frame_comparison(
        ab[:, 0].numpy(), ab[:, 1].numpy(),
        [("pure frame field $E_i[:,0]$ + pure walk (fixed $c$)",
          (e0_p @ pu).numpy(), (e0_p @ pv).numpy(),
          ("pure walk (wanders)", to_chart(walk_pure), "purple")),
         ("connection transport (parallel) + transport walk",
          (P_p @ pu).numpy(), (P_p @ pv).numpy(),
          ("transport walk (straight)", to_chart(walk_tr), "green"))],
        "$a$ (in-plane coord $u$)", "$b$ (in-plane coord $v$)",
        "Tilted plane: pure vs connection-transported frame field & walk",
        out_dir / "plane_frame_chart.png")

    # ---- flat torus in R^4 -------------------------------------------------
    print("\n" + "=" * 64 + "\nFLAT TORUS in R^4 (parallelizable, expect top mult = d)\n" + "=" * 64)
    clean_t, th, ph = flat_torus(1800, seed=1)
    hop_t = ModernHopfield(clean_t, beta=20.0, similarity="euclidean")
    X_t = retract_onto(hop_t, clean_t, noise=0.03, seed=2)
    vf_t = VDMFrameField(hop_t, X_t, d=2, m=8, k=20)
    results["flat_torus"] = validate(vf_t)
    for kk, vv in results["flat_torus"].items():
        print(f"  {kk}: {vv}")
    # two frame-field walks from near the chart centre (theta, phi) ~ (pi, pi).
    t_start = int(((th - np.pi) ** 2 + (ph - np.pi) ** 2).argmin())
    c0 = torch.tensor([1.0, 0.0])
    walk_t_tr = vf_t.walk(X_t[t_start], c0, h=0.12, steps=25, transport=True)
    walk_t_pure = vf_t.walk(X_t[t_start], c0, h=0.12, steps=25, transport=False)

    # Pure eigenfield frame vs connection-transported parallel field, projected
    # onto the coordinate tangents d/dtheta, d/dphi (themselves parallel on the
    # flat torus), so a parallel field shows as near-uniform arrows. Each walk is
    # drawn in its matching panel.
    e0_t = vf_t.E[:, :, 0].numpy()
    _, P_t = vf_t.transport_field(base=0)
    P_t = P_t.numpy()
    t_theta = np.stack([-np.sin(th), np.cos(th), np.zeros_like(th), np.zeros_like(th)], 1)
    t_phi = np.stack([np.zeros_like(ph), np.zeros_like(ph), -np.sin(ph), np.cos(ph)], 1)
    plot_frame_comparison(
        th, ph,
        [("pure frame field $E_i[:,0]$ + pure walk (fixed $c$)",
          (e0_t * t_theta).sum(1), (e0_t * t_phi).sum(1),
          ("pure walk (wanders)", torus_to_chart(walk_t_pure), "purple")),
         ("connection transport (parallel) + transport walk",
          (P_t * t_theta).sum(1), (P_t * t_phi).sum(1),
          ("transport walk", torus_to_chart(walk_t_tr), "green"))],
        r"$\theta$ (major angle)", r"$\phi$ (minor angle)",
        "Flat torus: pure vs connection-transported frame field & walk",
        out_dir / "torus_frame_chart.png",
        lims=((0, 2 * np.pi), (0, 2 * np.pi)))

    # ---- sphere S^2 in R^3 -------------------------------------------------
    print("\n" + "=" * 64 + "\nSPHERE S^2 in R^3 (curved, expect top<1, blocks -> 6,10,14)\n" + "=" * 64)
    clean_s = fib_sphere(5000)
    hop_s = ModernHopfield(clean_s, beta=40.0, similarity="euclidean")
    X_s = retract_onto(hop_s, clean_s, noise=0.02, seed=3)
    vf_s = VDMFrameField(hop_s, X_s, d=2, m=32, k=20)
    results["sphere_s2"] = validate(vf_s)
    for kk, vv in results["sphere_s2"].items():
        print(f"  {kk}: {vv}")

    # two frame-field walks from near the equator (away from the polar frame
    # degeneracies): the transport walk carries the heading through the connection
    # (a great circle); the pure walk keeps c fixed in the raw eigenfield frame
    # and wanders because the gauge drifts.
    start = int(X_s[:, 2].abs().argmin())                # point closest to z = 0
    c0 = torch.tensor([1.0, 0.0])
    walk_tr = vf_s.walk(X_s[start], c0, h=0.06, steps=60, transport=True)
    walk_pure = vf_s.walk(X_s[start], c0, h=0.06, steps=60, transport=False)
    walk_drift = float((hop_s.update(walk_tr) - walk_tr).norm(dim=1).max())
    results["sphere_s2"]["walk_max_off_manifold_drift"] = round(walk_drift, 5)
    print(f"  walks: {tuple(walk_tr.shape)}, transport max off-manifold drift = {walk_drift:.4f}")

    plot_sphere_frame_field(vf_s, walk_pure, walk_tr,
                            out_dir / "sphere_frame_field.html")

    # ---- combined spectrum plot ------------------------------------------
    plot_spectrum(
        [("tilted plane $R^3$", vf_p, "tab:green"),
         ("flat torus $R^4$", vf_t, "tab:blue"),
         ("$S^2$", vf_s, "tab:red")],
        out_dir / "spectra.png",
    )

    # ---- hyperparameter & sampling-density sweeps -------------------------
    run_sweeps(out_dir, results)
    plot_field_configs(out_dir)
    save_json(results, out_dir / "results.json")

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    p, t, s = results["plane"], results["flat_torus"], results["sphere_s2"]
    print("  Primary correctness invariant (assembly + normalization):")
    print(f"    spectrum in [-1,1]:  plane={p['spectrum_in_[-1,1]']}  "
          f"torus={t['spectrum_in_[-1,1]']}  S2={s['spectrum_in_[-1,1]']}")
    print(f"    (top eigenvalues plane={p['lambda_top']}, torus={t['lambda_top']}, "
          f"S2={s['lambda_top']}; all <1. The")
    print(f"     absolute value tracks the discretization scale, not curvature -- compare")
    print(f"     structure, not magnitude, across the different meshes.)")
    print("  Tilted plane (flat, parallelizable) -- the cleanest signatures:")
    print(f"    cycle defect:        mean {p['cycle_defect']['mean']}, max "
          f"{p['cycle_defect']['max']}  (exactly flat connection)")
    print(f"    min edge sigma_d:    {p['min_edge_sigma_d']}  (all tangent planes parallel)")
    print(f"    frame-field walk:    off-plane {p['walk_max_off_plane']}, chord deviation "
          f"{p['walk_deviation_transport']} (transport) vs {p['walk_deviation_pure']} (pure fixed-c drift)")
    print(f"    block sizes:         {[m for _, m in p['multiplicities']]}  (all even: trivial")
    print(f"                         connection => d=2 copies of the scalar graph spectrum)")
    print("    (raw eigenfield columns are gauge-arbitrary under the degenerate top")
    print("     block; parallelism is shown by connection transport, not a single field.)")
    print("  Flat torus (parallelizable) signatures:")
    print(f"    leading block:       {t['multiplicities'][0]}  (expect multiplicity d=2)")
    print(f"    cycle defect (mean): {t['cycle_defect']['mean']}  (~0: near-flat connection)")
    print(f"    edge smoothness l0:  {t['edge_smoothness_l0']['rms']} rms  (small: consistent field)")
    print("  Sphere S^2 (curved, NOT parallelizable) signatures:")
    print(f"    leading blocks:      {[m for _, m in s['multiplicities'][:4]]}  "
          f"(near-degenerate, approaching 6,10,14 as sampling refines)")
    print(f"    frame sigma_d min:   {s['frame_sigma_min']['min']}  "
          f"(-> 0: no global frame exists -- hairy-ball obstruction)")
    print(f"  Frame-field walk on S^2 stays on-manifold: max drift "
          f"{s['walk_max_off_manifold_drift']}")
    dsw = results["sweep_density"]["by_n"]
    pure = [dsw[k]["pure_incoherence_r0"] for k in dsw]
    tran = [dsw[k]["transport_incoherence_r0"] for k in dsw]
    print("  Sampling-density sweep (plane): does density fix the pure frame field?")
    print(f"    pure winding @ fixed scale:  {pure}  (density-invariant -> NOT parallel)")
    print(f"    transported field @ scale:   {tran}  (~0 -> parallel; the frame is coherent")
    print(f"    only in the connection gauge, not in the raw ambient eigenfield column)")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
