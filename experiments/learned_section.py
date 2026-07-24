"""Atomic test: can a learned section reproduce the VDM parallel frame?

Phase 0 of the world-model plan. Before letting a walk mechanism shape a
*learned* manifold, verify the trainable frame component in isolation on fixed
manifolds where the answer is known: a small MLP ``g: R^p -> R^{p x d}`` is
projected onto the (stop-grad) Hopfield tangent planes and orthonormalized,

    V_i = Q_i^T g(x_i)   (d, d),      R_i = polar(V_i),      E_i = Q_i R_i,

and trained with the natural parallelism objective over the VDM kNN graph

    L = mean_{(i,j) in E} || R_i - O_ij R_j ||_F^2,

whose minimum on a flat/parallelizable manifold is a genuinely parallel frame
(the ambient mismatch of connection-transported frames equals this intrinsic
residual). Geometry (``Q``, ``O``) is fixed and stop-grad -- only ``g`` learns.
The explicit alignment loss is allowed HERE because this is a capacity /
trainability test; in the world model, consistency must emerge from the action
loss instead.

Success criteria, judged against the gauge-invariant references:
  * fixed-scale incoherence of the learned frame ~ transported field (~0),
    far below the pure eigenfield column (~0.36);
  * gauge-aligned angle to the VDM connection-transported frame ~ 0 everywhere;
  * a walk that keeps ``c`` FIXED in the learned frame (no transport
    reprojection!) stays straight on the plane / chart-straight on the torus.

Runs on the tilted plane (R^3) and the flat torus (R^4), both d=2. Outputs
(figures + results.json) go to ``logs/<timestamp>_learned_section/``.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn, Tensor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).parent.parent))
from hopfield import ModernHopfield
from vdm import VDMFrameField, _polar
from runs import run_dir, save_json
from vdm_frame_field import (tilted_plane, flat_torus, retract_onto,
                             grid_subsample, torus_to_chart)

STEPS = 3000
LR = 1e-3
ORIENT_W = 1.0         # weight of the det(V) > 0 orientation penalty
COND_W = 0.1           # weight of the V^T V ~ I conditioning penalty
SEED = 0


# ── learned section ───────────────────────────────────────────────────────────
class SectionNet(nn.Module):
    """MLP ``x -> d`` candidate ambient vectors; the frame is made downstream."""

    def __init__(self, p: int, d: int, hidden: int = 128):
        super().__init__()
        self.p, self.d = p, d
        self.net = nn.Sequential(
            nn.Linear(p, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, p * d),
        ).double()

    def forward(self, x: Tensor) -> Tensor:              # (B, p) -> (B, p, d)
        return self.net(x).reshape(-1, self.p, self.d)


def section_coeffs(net: SectionNet, Q: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
    """Raw and orthonormalized intrinsic frames ``(V, R)`` for a batch.

    ``V_i = Q_i^T g(x_i)`` (the projector step is implicit: only the tangent
    component of ``g`` survives), ``R_i = polar(V_i)``. ``Q`` is fixed geometry
    (caller detaches). ``R`` lands in O(d); keeping ``det V > 0`` (see the
    training penalty) pins it to SO(d) so no reflection domain walls form.
    """
    V = torch.einsum("bpd,bpe->bde", Q, net(x))          # Q^T g, (B, d, d)
    W, _, Zh = torch.linalg.svd(V)
    return V, W @ Zh


def frame_coeffs(net: SectionNet, Q: Tensor, x: Tensor) -> Tensor:
    return section_coeffs(net, Q, x)[1]


def train_section(vf: VDMFrameField, label: str) -> tuple[SectionNet, list[float]]:
    """Fit the section net to the edge-alignment loss on ``vf``'s graph.

    Besides the alignment term, two smooth penalties on the raw ``V`` (per-point
    normalized to ``Vn``, so scale cannot game them):

      * orientation -- ``relu(0.1 - det Vn)``: ``polar`` maps to O(d), and a
        section with mixed det signs has topological domain walls the alignment
        loss cannot remove by gradient descent (observed as isolated 90deg/180deg
        defects). Pushing ``det V`` positive everywhere pins the frame to SO(d).
      * conditioning -- ``||Vn^T Vn - I||^2``: keeps ``V`` away from the singular
        set where the SVD gradient blows up.
    """
    edges = torch.tensor(list(vf._O.keys()), dtype=torch.long)      # (E, 2), i<j
    Ostack = torch.stack([vf._O[(int(i), int(j))] for i, j in edges])  # (E, d, d)
    X = vf.points                                        # fixed cloud
    Q = vf.Q.detach()
    eye = torch.eye(vf.d, dtype=torch.float64)

    net = SectionNet(vf.p, vf.d)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    losses = []
    for step in range(STEPS):
        V, R = section_coeffs(net, Q, X)                 # (n, d, d) each
        Ri, Rj = R[edges[:, 0]], R[edges[:, 1]]
        align = ((Ri - Ostack @ Rj) ** 2).sum(dim=(1, 2)).mean()
        Vn = V * (np.sqrt(vf.d) / V.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12))
        orient = torch.relu(0.1 - torch.linalg.det(Vn)).mean()
        cond = ((Vn.transpose(1, 2) @ Vn - eye) ** 2).sum(dim=(1, 2)).mean()
        loss = align + ORIENT_W * orient + COND_W * cond
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(align.detach()))
        if step % 250 == 0 or step == STEPS - 1:
            print(f"  [{label}] step {step:>4}  align {align:.3e}  "
                  f"orient {orient:.3e}  cond {cond:.3e}")
    return net, losses


# ── orientation canonicalization ──────────────────────────────────────────────
def canonicalize_orientation(vf: VDMFrameField) -> int:
    """Make the ``Q_i`` orientations edge-coherent: ``det O_ij > 0`` everywhere.

    The SVD hands out each tangent basis with an arbitrary orientation, so
    ``det O_ij`` is an incoherent +-1 across the graph (31% negative on the
    torus). Any absolute orientation penalty on the learned section is then
    frustrated: alignment wants ``det R_i = det(O_ij) det R_j`` while the penalty
    wants all ``det R_i = +1``. On an orientable manifold a coherent choice
    exists -- propagate a sign over a BFS spanning tree and flip the last column
    of ``Q_i`` where needed (the discrete analogue of picking an oriented atlas).
    ``_O`` and the intrinsic sections ``u`` are flipped consistently, so ambient
    quantities (``fields``, ``E``, transport, ``frame_at``) are unchanged.

    Returns the number of non-tree edges still frustrated (0 unless the sampled
    manifold is non-orientable or the graph is geometrically inconsistent).
    """
    from collections import deque

    sign = np.ones(vf.n)
    seen = [False] * vf.n
    seen[0] = True
    rows = vf.W.tolil().rows
    dq = deque([0])
    while dq:
        i = dq.popleft()
        for j in rows[i]:
            if not seen[j]:
                seen[j] = True
                sign[j] = sign[i] * np.sign(float(torch.det(vf.O(i, j))))
                dq.append(j)

    flip_idx = np.where(sign < 0)[0]
    vf.Q[flip_idx, :, -1] *= -1                          # Q_i <- Q_i diag(1,..,-1)
    vf.u[:, flip_idx, -1] *= -1                          # keeps fields = Q u fixed
    frustrated = 0
    for (i, j), O in vf._O.items():
        if sign[i] < 0:
            O[-1, :] *= -1                               # O_ij <- F_i O_ij F_j
        if sign[j] < 0:
            O[:, -1] *= -1
        if float(torch.det(O)) < 0:
            frustrated += 1
    print(f"  orientation: flipped {len(flip_idx)}/{vf.n} frames, "
          f"{frustrated} frustrated edges remain")
    return frustrated


# ── references & metrics ──────────────────────────────────────────────────────
def transported_frame(vf: VDMFrameField, base: int) -> tuple[Tensor, Tensor]:
    """Connection-transported full frame: intrinsic ``T (n,d,d)``, ambient ``(n,p,d)``.

    ``transport_field`` carries one vector; transport is linear, so transporting
    the basis ``e_1, e_2`` transports the whole (orthonormal) frame.
    """
    cols_v, cols_P = [], []
    for l in range(vf.d):
        e = torch.zeros(vf.d, dtype=torch.float64)
        e[l] = 1.0
        v, P = vf.transport_field(base=base, v0=e)
        cols_v.append(v)
        cols_P.append(P)
    T = torch.stack(cols_v, dim=2)                       # (n, d, d)
    A = torch.stack(cols_P, dim=2)                       # (n, p, d)
    return T, A


def gauge_aligned_angles(R: Tensor, T: Tensor) -> Tensor:
    """Per-point rotation angle between frames after ONE global gauge rotation.

    The alignment loss fixes the section only up to a global O(d) gauge; solve
    Procrustes ``G = polar(sum_i T_i^T R_i)`` and report the residual rotation
    angle of ``(T_i G)^T R_i``. A global reflection is part of the gauge freedom:
    if ``det G < 0`` flip one transported column and re-solve.
    """
    G = _polar((T.transpose(1, 2) @ R).sum(0))
    if torch.det(G) < 0:
        T = T.clone()
        T[:, :, 1] *= -1
        G = _polar((T.transpose(1, 2) @ R).sum(0))
    D = (T @ G).transpose(1, 2) @ R                      # (n, d, d), ~rotations
    cos = ((D[:, 0, 0] + D[:, 1, 1]) / 2).clamp(-1.0, 1.0)
    return torch.arccos(cos)                             # (n,) radians


def angle_report(ang: Tensor) -> dict:
    deg = ang * 180 / np.pi
    return {"median": round(float(deg.median()), 4),
            "max": round(float(deg.max()), 4),
            "defect_frac_gt10deg": round(float((deg > 10).double().mean()), 5)}


def fixed_scale_incoherence(vf: VDMFrameField, fields: dict[str, Tensor],
                            r0: float = 0.3) -> dict[str, float]:
    """Mean ``1 - |<f_i, f_j>|`` over point pairs at ambient distance ~``r0``.

    Same density-invariant metric as the vdm_frame_field sweep: measures whether
    a unit field winds over a fixed distance (parallel -> ~0).
    """
    D = torch.cdist(vf.points, vf.points)
    pair = torch.triu((D > 0.85 * r0) & (D < 1.15 * r0), diagonal=1).nonzero()
    i, j = pair[:, 0], pair[:, 1]
    out = {}
    for name, f in fields.items():
        f = torch.nn.functional.normalize(f, dim=1)
        out[name] = round(float((1 - (f[i] * f[j]).sum(1).abs()).mean()), 5)
    return out


def learned_walk(vf: VDMFrameField, net: SectionNet, x0: Tensor, c: Tensor,
                 h: float, steps: int) -> tuple[Tensor, Tensor]:
    """Walk keeping ``c`` FIXED in the learned frame -- no transport reprojection.

    This is the mechanism the world model will use: if the learned section is
    globally consistent, a fixed intrinsic heading suffices (contrast with the
    pure walk, where the gauge scramble makes fixed-``c`` wander).

    Returns ``(traj (steps+1, p), dirs (steps, p))`` -- the trajectory and the
    unit field direction ``E c`` used at each step, so field-induced heading
    rotation can be separated from retraction-induced drift.
    """
    x = x0.double().clone()
    traj, dirs = [x.clone()], []
    with torch.no_grad():
        for _ in range(steps):
            Qy = vf._frames_for(x[None, :])[0]           # (1, p, d) local tangent
            E = Qy[0] @ frame_coeffs(net, Qy, x[None, :])[0]     # (p, d)
            direction = E @ c
            dirs.append(direction.clone())
            x = vf.hop.update(x + h * direction).double()
            traj.append(x.clone())
    return torch.stack(traj), torch.stack(dirs)


def unwrapped_torus_chart(w: Tensor) -> np.ndarray:
    """Torus walk -> continuous (theta, phi) path (unwrapped, no seam breaks)."""
    w = w.numpy()
    th = np.unwrap(np.arctan2(w[:, 1], w[:, 0]))
    ph = np.unwrap(np.arctan2(w[:, 3], w[:, 2]))
    return np.stack([th, ph], 1)


def matched_c(vf: VDMFrameField, x0: Tensor, d0: Tensor) -> Tensor:
    """Intrinsic ``c`` that makes ``vf.walk`` start in the ambient direction ``d0``.

    ``c = (1, 0)`` names different world directions in different gauges (learned
    frame vs the Nystrom eigenfield frame), so walks are only comparable after
    matching their initial ambient heading.
    """
    c = vf.frame_at(x0).E.T @ d0.double()
    return c / c.norm().clamp_min(1e-12)


def walk_fan(vf: VDMFrameField, net: SectionNet, x0: Tensor, chart2d,
             h: float, steps: int, n_dir: int = 8) -> dict:
    """Deviation stats over a fan of directions: learned vs matched transport.

    Isolates mechanism quality from path luck -- retraction drift depends on the
    sampling-density fluctuations each particular path crosses.
    """
    dev_l, dev_t = [], []
    for a in np.linspace(0, 2 * np.pi, n_dir, endpoint=False):
        c = torch.tensor([np.cos(a), np.sin(a)], dtype=torch.float64)
        wl, dirs = learned_walk(vf, net, x0, c, h=h, steps=steps)
        wt = vf.walk(x0, matched_c(vf, x0, dirs[0]), h=h, steps=steps,
                     transport=True)
        for w, acc in ((wl, dev_l), (wt, dev_t)):
            xy = chart2d(w)
            xy = xy[~np.isnan(xy).any(1)]
            d = xy[-1] - xy[0]; d = d / np.linalg.norm(d)
            rel = xy - xy[0]
            acc.append(float(np.abs(rel - np.outer(rel @ d, d)).max()))
    return {"learned": {"mean": round(float(np.mean(dev_l)), 4),
                        "max": round(float(np.max(dev_l)), 4)},
            "transport": {"mean": round(float(np.mean(dev_t)), 4),
                          "max": round(float(np.max(dev_t)), 4)}}


def heading_rotation(xy: np.ndarray) -> float:
    """Max angle (deg) between any displacement and the initial one, in-chart."""
    seg = np.diff(xy, axis=0)
    return vector_rotation(seg)


def vector_rotation(seg: np.ndarray) -> float:
    """Max angle (deg) of a sequence of chart vectors relative to the first."""
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-9]
    a = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    return float(np.abs(a - a[0]).max() * 180 / np.pi)


# ── plots ─────────────────────────────────────────────────────────────────────
def plot_glyphs(ax, cx, cy, frames_2d: list[np.ndarray], colors, nbins=13):
    """Tensor-style crossed-segment glyphs (plane_tangent_field visual language)."""
    sub = grid_subsample(cx, cy, nbins=nbins)
    r = 0.42 * (cx.max() - cx.min()) / nbins
    for i in sub:
        ax.add_patch(Circle((cx[i], cy[i]), r, fill=False, ec="0.6", lw=0.6,
                            zorder=3))
        for f, color in zip(frames_2d, colors):
            d = f[i] / (np.linalg.norm(f[i]) + 1e-12) * r
            ax.plot([cx[i] - d[0], cx[i] + d[0]], [cy[i] - d[1], cy[i] + d[1]],
                    color=color, lw=2.0, solid_capstyle="round", zorder=4)


def glyph_panels(cx, cy, panels, xlabel, ylabel, suptitle, save_path, lims=None):
    """Side-by-side glyph charts; ``panels = (title, [f1_2d, f2_2d], walk_xy)``."""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 6.8),
                             squeeze=False)
    for ax, (title, frames, walk) in zip(axes[0], panels):
        plot_glyphs(ax, cx, cy, frames, ("royalblue", "crimson"))
        if walk is not None:
            wlabel, xy, wcolor = walk
            ax.plot(xy[:, 0], xy[:, 1], "-", color=wcolor, lw=2.2, zorder=5,
                    label=wlabel)
            ax.scatter([xy[0, 0]], [xy[0, 1]], c=wcolor, s=70, edgecolors="k",
                       zorder=6)
        handles = [Line2D([0], [0], color="royalblue", lw=2.2, label="$e_1$"),
                   Line2D([0], [0], color="crimson", lw=2.2, label="$e_2$")]
        if walk is not None:
            handles.append(Line2D([0], [0], color=walk[2], lw=2.2, label=walk[0]))
        ax.legend(handles=handles, fontsize=8, loc="upper right")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(title)
        if lims is not None:
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir = run_dir("learned_section")
    results = {"steps": STEPS, "lr": LR}
    loss_curves = {}

    # ---- tilted plane in R^3 -----------------------------------------------
    print("\n" + "=" * 64 + "\nTILTED PLANE (d=2, R^3)\n" + "=" * 64)
    clean_p, ab, (pu, pv, pn) = tilted_plane(1500, half=2.0, seed=1)
    hop_p = ModernHopfield(clean_p, beta=12.0, similarity="euclidean")
    X_p = retract_onto(hop_p, clean_p, noise=0.03, seed=2)
    vf_p = VDMFrameField(hop_p, X_p, d=2, m=8, k=20)
    results["plane_frustrated_edges"] = canonicalize_orientation(vf_p)

    net_p, loss_curves["plane"] = train_section(vf_p, "plane")
    torch.save(net_p.state_dict(), out_dir / "net_plane.pt")
    base_p = int((X_p ** 2).sum(1).argmin())
    T_p, A_p = transported_frame(vf_p, base_p)
    with torch.no_grad():
        R_p = frame_coeffs(net_p, vf_p.Q, vf_p.points)   # (n, d, d)
        E_p = vf_p.Q @ R_p                               # ambient learned frame

    ang = gauge_aligned_angles(R_p, T_p)
    inc = fixed_scale_incoherence(vf_p, {
        "pure": vf_p.E[:, :, 0], "learned": E_p[:, :, 0], "transport": A_p[:, :, 0],
    })
    c0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    wl, dirs_l = learned_walk(vf_p, net_p, X_p[base_p], c0, h=0.08, steps=15)
    wp = vf_p.walk(X_p[base_p], c0, h=0.08, steps=15, transport=False)
    wt = vf_p.walk(X_p[base_p], matched_c(vf_p, X_p[base_p], dirs_l[0]),
                   h=0.08, steps=15, transport=True)

    def chart(w, u, v):
        return torch.stack([w @ u, w @ v], 1).numpy()

    def straightness(xy):
        d = xy[-1] - xy[0]; d = d / np.linalg.norm(d)
        rel = xy - xy[0]
        return float(np.abs(rel - np.outer(rel @ d, d)).max())

    results["plane"] = {
        "final_alignment_loss": round(loss_curves["plane"][-1], 8),
        "incoherence_r0": inc,
        "angle_to_transport_deg": angle_report(ang),
        "walk_deviation": {
            "learned_fixed_c": round(straightness(chart(wl, pu, pv)), 4),
            "pure_fixed_c": round(straightness(chart(wp, pu, pv)), 4),
            "vdm_transport": round(straightness(chart(wt, pu, pv)), 4)},
        "walk_heading_rotation_deg": {
            "learned_field_dirs": round(vector_rotation(chart(dirs_l, pu, pv)), 3),
            "learned_displacements": round(heading_rotation(chart(wl, pu, pv)), 3),
            "transport_displacements": round(heading_rotation(chart(wt, pu, pv)), 3)},
        "walk_fan_deviation": walk_fan(vf_p, net_p, X_p[base_p],
                                       lambda w: chart(w, pu, pv),
                                       h=0.08, steps=15),
    }
    print("  plane results:", results["plane"])

    cx, cy = (X_p @ pu).numpy(), (X_p @ pv).numpy()
    glyph_panels(
        cx, cy,
        [("learned section (fixed-$c$ walk, no transport)",
          [(E_p[:, :, l] @ torch.stack([pu, pv], 1)).numpy() for l in range(2)],
          ("learned walk", chart(wl, pu, pv), "green")),
         ("VDM connection transport (reference)",
          [(A_p[:, :, l] @ torch.stack([pu, pv], 1)).numpy() for l in range(2)],
          ("VDM transport walk", chart(wt, pu, pv), "darkorange"))],
        "plane coordinate $a$", "plane coordinate $b$",
        "Tilted plane: learned section vs connection-transported frame",
        out_dir / "plane_learned_vs_transport.png")

    # ---- flat torus in R^4 -------------------------------------------------
    print("\n" + "=" * 64 + "\nFLAT TORUS (d=2, R^4) -- parallel field is NOT ambient-constant\n" + "=" * 64)
    clean_t, th, ph = flat_torus(1800, seed=1)
    hop_t = ModernHopfield(clean_t, beta=20.0, similarity="euclidean")
    X_t = retract_onto(hop_t, clean_t, noise=0.03, seed=2)
    vf_t = VDMFrameField(hop_t, X_t, d=2, m=8, k=20)
    results["torus_frustrated_edges"] = canonicalize_orientation(vf_t)

    net_t, loss_curves["torus"] = train_section(vf_t, "torus")
    torch.save(net_t.state_dict(), out_dir / "net_torus.pt")
    T_t, A_t = transported_frame(vf_t, base=0)
    with torch.no_grad():
        R_t = frame_coeffs(net_t, vf_t.Q, vf_t.points)
        E_t = vf_t.Q @ R_t

    ang_t = gauge_aligned_angles(R_t, T_t)
    inc_t = fixed_scale_incoherence(vf_t, {
        "pure": vf_t.E[:, :, 0], "learned": E_t[:, :, 0], "transport": A_t[:, :, 0],
    })
    t_start = int(((th - np.pi) ** 2 + (ph - np.pi) ** 2).argmin())
    wl_t, dirs_t = learned_walk(vf_t, net_t, X_t[t_start], c0, h=0.12, steps=25)
    wp_t = vf_t.walk(X_t[t_start], c0, h=0.12, steps=25, transport=False)
    wt_t = vf_t.walk(X_t[t_start], matched_c(vf_t, X_t[t_start], dirs_t[0]),
                     h=0.12, steps=25, transport=True)

    def chart_straightness(w):
        return straightness(unwrapped_torus_chart(w))

    results["torus"] = {
        "final_alignment_loss": round(loss_curves["torus"][-1], 8),
        "incoherence_r0": inc_t,
        "angle_to_transport_deg": angle_report(ang_t),
        "walk_chart_deviation": {
            "learned_fixed_c": round(chart_straightness(wl_t), 4),
            "pure_fixed_c": round(chart_straightness(wp_t), 4),
            "vdm_transport": round(chart_straightness(wt_t), 4)},
        "walk_fan_deviation": walk_fan(vf_t, net_t, X_t[t_start],
                                       unwrapped_torus_chart, h=0.12, steps=25),
    }
    print("  torus results:", results["torus"])

    # chart-frame comparison: project onto the coordinate tangents (parallel on
    # the flat torus), so a parallel frame shows as identical crosses everywhere
    t_theta = torch.tensor(np.stack([-np.sin(th), np.cos(th),
                                     np.zeros_like(th), np.zeros_like(th)], 1))
    t_phi = torch.tensor(np.stack([np.zeros_like(ph), np.zeros_like(ph),
                                   -np.sin(ph), np.cos(ph)], 1))

    def to_chart_frame(F):                               # (n, p) -> (n, 2)
        return np.stack([(F * t_theta).sum(1).numpy(), (F * t_phi).sum(1).numpy()], 1)

    glyph_panels(
        th, ph,
        [("learned section (fixed-$c$ walk, no transport)",
          [to_chart_frame(E_t[:, :, l]) for l in range(2)],
          ("learned walk", torus_to_chart(wl_t), "green")),
         ("VDM connection transport (reference)",
          [to_chart_frame(A_t[:, :, l]) for l in range(2)],
          ("VDM transport walk", torus_to_chart(wt_t), "darkorange"))],
        r"$\theta$", r"$\phi$",
        "Flat torus: learned section vs connection-transported frame",
        out_dir / "torus_learned_vs_transport.png",
        lims=((0, 2 * np.pi), (0, 2 * np.pi)))

    # ---- angle maps (defect diagnostic) ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    for ax, (name, xx, yy, a, xl, yl) in zip(axes, [
            ("tilted plane", cx, cy, ang, "$a$", "$b$"),
            ("flat torus", th, ph, ang_t, r"$\theta$", r"$\phi$")]):
        sc = ax.scatter(xx, yy, c=a.numpy() * 180 / np.pi, s=8, cmap="inferno",
                        vmin=0, vmax=90)
        fig.colorbar(sc, ax=ax, label="angle to transport [deg]")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_aspect("equal")
        ax.set_title(name)
    fig.suptitle("Learned section: per-point angle to the VDM transported frame "
                 "(bright = defect)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "angle_maps.png", dpi=150)
    print(f"Saved {out_dir / 'angle_maps.png'}")
    plt.close(fig)

    # ---- loss curves --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, curve in loss_curves.items():
        ax.semilogy(curve, label=name)
    ax.set_xlabel("step"); ax.set_ylabel("edge alignment loss")
    ax.set_title("Learned-section training (alignment to the VDM connection)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=150)
    print(f"Saved {out_dir / 'loss_curves.png'}")
    plt.close(fig)

    save_json(results, out_dir / "results.json")

    print("\n" + "=" * 64 + "\nVERDICT\n" + "=" * 64)
    for name in ("plane", "torus"):
        r = results[name]
        inc = r["incoherence_r0"]
        print(f"  {name}: incoherence pure={inc['pure']} learned={inc['learned']} "
              f"transport={inc['transport']}")
        a = r["angle_to_transport_deg"]
        print(f"         angle to transport: median {a['median']}deg, max {a['max']}deg, "
              f"defects(>10deg) {a['defect_frac_gt10deg'] * 100:.2f}%")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
