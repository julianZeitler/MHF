"""
Modern Hopfield Network experiment — torus manifold embedded in 3D.
"""
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent))
from runs import run_dir, save_json
from visualization import energy_point

# ── parameters ──────────────────────────────────────────────────────────────
N_theta = 40
N_phi = 40
beta = 8.0
max_steps = 200
tol = 1e-7
mode = "euclidean"
noise_std = 0.05

# DoG activation on logits before softmax: f(l) = exp(-l²/2σ1²) − c·exp(-l²/2σ2²)
# center-surround on the similarity scores (σ1 < σ2). Toggle to test.
dog = True
dog_beta = 150.0  # sharpness gain: restores softmax dynamic range after DoG squash
dog_warmup = 1    # first N steps run plain Gaussian, then DoG kicks in (0 = pure DoG)
dog_sigma1 = 0.4  # narrow center lobe → spikier
dog_sigma2 = 3.0
dog_c = 0.5

R = 2.0  # major radius
r = 0.8  # minor radius

torch.manual_seed(42)

# ── output directory ────────────────────────────────────────────────────────
out_dir = run_dir("torus")
config = {
    "N_theta": N_theta, "N_phi": N_phi, "beta": beta, "max_steps": max_steps,
    "tol": tol, "mode": mode, "noise_std": noise_std, "dog": dog,
    "dog_beta": dog_beta, "dog_warmup": dog_warmup, "dog_sigma1": dog_sigma1,
    "dog_sigma2": dog_sigma2, "dog_c": dog_c, "R": R, "r": r,
}
save_json(config, out_dir / "config.json")


# ── torus geometry ──────────────────────────────────────────────────────────
def torus_point(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    x = (R + r * torch.cos(phi)) * torch.cos(theta)
    y = (R + r * torch.cos(phi)) * torch.sin(theta)
    z = r * torch.sin(phi)
    return torch.stack([x, y, z], dim=0)


# Equal-area sampling. Surface element dA = r·(R + r·cos φ) dθ dφ, so a uniform
# (θ, φ) grid over-samples the inner equator (small circumference R − r). Keep φ
# on a uniform grid (arc spacing r·Δφ constant) and set each ring's θ-count
# proportional to its circumference (R + r·cos φ). Then the θ arc spacing is
# 2π(R + r·cos φ)/n_ring = 2πR/N_theta — also constant — giving isotropic,
# constant per-area point density.
golden = torch.pi * (3.0 - 5.0 ** 0.5)  # golden angle, staggers ring seams
phi_centers = (torch.arange(N_phi) + 0.5) * (2 * torch.pi / N_phi)

theta_list, phi_list = [], []
for k, phi_i in enumerate(phi_centers):
    circ = (R + r * torch.cos(phi_i)) / R          # ∝ ring circumference
    n_ring = max(1, int(round(N_theta * circ.item())))
    theta_ring = torch.arange(n_ring) * (2 * torch.pi / n_ring) + k * golden
    theta_list.append(theta_ring)
    phi_list.append(phi_i.expand(n_ring))

theta_flat = torch.cat(theta_list)
phi_flat = torch.cat(phi_list)

X = torus_point(theta_flat, phi_flat)  # (3, ~N_theta*N_phi)
X = X + noise_std * torch.randn_like(X)
print(f"Sampled {X.shape[1]} patterns (equal-area) on torus")


# ── core functions ──────────────────────────────────────────────────────────
def update(xi: torch.Tensor, use_dog: bool = None) -> torch.Tensor:
    if use_dog is None:
        use_dog = dog
    xi_d = xi.double()
    X_d = X.double()
    if mode == "euclidean":
        diff = X_d.T - xi_d.unsqueeze(0)
        d2 = (diff ** 2).sum(1)
        logits = -0.5 * beta * d2
        if use_dog:
            before = logits
            logits = dog_activation(d2)
            _debug_logits(before, logits)
    else:
        logits = beta * (X_d.T @ xi_d)

    w = torch.softmax(logits, dim=0)
    return (X_d @ w).float()


_debug_done = False


def _debug_logits(before: torch.Tensor, after: torch.Tensor) -> None:
    global _debug_done
    if _debug_done:
        return
    _debug_done = True
    # sort by similarity (highest logit = closest pattern) and show top/bottom
    order = torch.argsort(before, descending=True)
    b, a = before[order], after[order]
    print("\n── DoG logits (sorted by pre-activation, closest→farthest) ──")
    print(f"  pre  range: [{before.min():.3f}, {before.max():.3f}]")
    print(f"  post range: [{after.min():.3f}, {after.max():.3f}]")
    print(f"  {'rank':>5} {'pre':>10} {'post':>10}")
    for i in list(range(5)) + ["…"] + list(range(len(b) - 3, len(b))):
        if i == "…":
            print(f"  {'…':>5}")
            continue
        print(f"  {i:>5} {b[i].item():>10.4f} {a[i].item():>10.4f}")
    print("──────────────────────────────────────────────────────────\n")


def dog_activation(d2: torch.Tensor) -> torch.Tensor:
    # center-surround on squared distance: peak at d=0, surround suppresses mid-range
    g1 = torch.exp(-d2 / (2 * dog_sigma1 ** 2))
    g2 = torch.exp(-d2 / (2 * dog_sigma2 ** 2))
    return dog_beta * (g1 - dog_c * g2)


def run(xi_init: torch.Tensor) -> torch.Tensor:
    xi = xi_init.clone().float()
    traj = [xi.clone()]
    for step in range(max_steps):
        # warmup: first `dog_warmup` steps run plain Gaussian, then DoG
        use_dog = dog and step >= dog_warmup
        xi_new = update(xi, use_dog)
        traj.append(xi_new.clone())
        if (xi_new - xi).norm() < tol:
            break
        xi = xi_new
    return torch.stack(traj)


# ── 2D energy surface on torus coordinates ──────────────────────────────────
print("Computing 2D energy surface on torus...")
res_theta = 120
res_phi = 60
theta_eval = torch.linspace(0, 2 * torch.pi, res_theta)
phi_eval = torch.linspace(0, 2 * torch.pi, res_phi)
theta_eg, phi_eg = torch.meshgrid(theta_eval, phi_eval, indexing="ij")

E_surface = np.zeros((res_theta, res_phi))
for i in range(res_theta):
    for j in range(res_phi):
        pt = torus_point(theta_eg[i, j], phi_eg[i, j])
        E_surface[i, j] = energy_point(pt, X.T, beta, mode=mode)

fig, ax = plt.subplots(figsize=(10, 5))
cf = ax.contourf(
    theta_eval.numpy(), phi_eval.numpy(), E_surface.T,
    levels=40, cmap="Blues_r", alpha=0.9,
)
fig.colorbar(cf, ax=ax, label=r"$E(\xi)$", shrink=0.85)
ax.contour(
    theta_eval.numpy(), phi_eval.numpy(), E_surface.T,
    levels=20, colors="steelblue", linewidths=0.4, alpha=0.5,
)
ax.set_xlabel(r"$\theta$ (major angle)")
ax.set_ylabel(r"$\phi$ (minor angle)")
ax.set_title(f"Energy surface on torus ({mode}, " + r"$\beta$=" + f"{beta})")
fig.tight_layout()
path_2d = out_dir / "torus_energy_surface.png"
fig.savefig(path_2d, dpi=150)
print(f"Saved {path_2d}")
plt.close(fig)

# ── slices along coordinate axes ────────────────────────────────────────────
print("Computing energy slices...")
phi_slices = [0.0, np.pi / 2, np.pi]
theta_slices = [0.0, np.pi / 2, np.pi]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# θ slices (fix θ, vary φ)
ax = axes[0]
for th in theta_slices:
    energies = []
    for j in range(res_phi):
        pt = torus_point(torch.tensor(th), phi_eval[j])
        energies.append(energy_point(pt, X.T, beta, mode=mode))
    ax.plot(phi_eval.numpy(), energies, linewidth=2.0,
            label=rf"$\theta = {th:.2f}$")
ax.set_xlabel(r"$\phi$ (minor angle)")
ax.set_ylabel(r"$E(\xi)$")
ax.set_title(r"Energy slices at fixed $\theta$")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# φ slices (fix φ, vary θ)
ax = axes[1]
for ph in phi_slices:
    energies = []
    for i in range(res_theta):
        pt = torus_point(theta_eval[i], torch.tensor(ph))
        energies.append(energy_point(pt, X.T, beta, mode=mode))
    ax.plot(theta_eval.numpy(), energies, linewidth=2.0,
            label=rf"$\phi = {ph:.2f}$")
ax.set_xlabel(r"$\theta$ (major angle)")
ax.set_ylabel(r"$E(\xi)$")
ax.set_title(r"Energy slices at fixed $\phi$")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

fig.tight_layout()
path_slices = out_dir / "torus_energy_slices.png"
fig.savefig(path_slices, dpi=150)
print(f"Saved {path_slices}")
plt.close(fig)

# ── 3D interactive plot with torus surface + trajectories (plotly) ───────────
print("Computing 3D torus plot with trajectories...")

n_render = 80
theta_r = torch.linspace(0, 2 * torch.pi, n_render)
phi_r = torch.linspace(0, 2 * torch.pi, n_render)
theta_mesh, phi_mesh = torch.meshgrid(theta_r, phi_r, indexing="ij")
x_mesh = (R + r * torch.cos(phi_mesh)) * torch.cos(theta_mesh)
y_mesh = (R + r * torch.cos(phi_mesh)) * torch.sin(theta_mesh)
z_mesh = r * torch.sin(phi_mesh)

fig3d = go.Figure()

fig3d.add_trace(go.Surface(
    x=x_mesh.numpy(), y=y_mesh.numpy(), z=z_mesh.numpy(),
    opacity=0.2, colorscale=[[0, "cornflowerblue"], [1, "cornflowerblue"]],
    showscale=False, name="torus",
    hoverinfo="skip",
))

fig3d.add_trace(go.Scatter3d(
    x=X[0].numpy(), y=X[1].numpy(), z=X[2].numpy(),
    mode="markers",
    marker=dict(size=2, color="black", opacity=0.6),
    name="patterns",
))

starts = [
    torus_point(torch.tensor(0.3), torch.tensor(0.5)) + 0.3 * torch.randn(3),
    torus_point(torch.tensor(2.5), torch.tensor(1.8)) + 0.4 * torch.randn(3),
    torus_point(torch.tensor(4.5), torch.tensor(4.0)) + 0.25 * torch.randn(3),
]
colors_traj = ["red", "lime", "orange"]

traj_records = []
for idx, (start, col) in enumerate(zip(starts, colors_traj)):
    traj = run(start)
    t = traj.numpy()
    traj_records.append({"start": start.tolist(), "converged": traj[-1].tolist(),
                         "steps": len(traj) - 1})
    fig3d.add_trace(go.Scatter3d(
        x=t[:, 0], y=t[:, 1], z=t[:, 2],
        mode="lines",
        line=dict(color=col, width=5),
        name=f"trajectory {idx + 1}",
    ))
    fig3d.add_trace(go.Scatter3d(
        x=[t[0, 0]], y=[t[0, 1]], z=[t[0, 2]],
        mode="markers",
        marker=dict(size=6, color=col, symbol="circle",
                    line=dict(color="black", width=1)),
        name=f"start {idx + 1}",
        showlegend=False,
    ))
    fig3d.add_trace(go.Scatter3d(
        x=[t[-1, 0]], y=[t[-1, 1]], z=[t[-1, 2]],
        mode="markers",
        marker=dict(size=8, color=col, symbol="diamond",
                    line=dict(color="black", width=1)),
        name=f"end {idx + 1}",
        showlegend=False,
    ))
    print(f"  traj {idx+1}: {start.numpy()} → {traj[-1].numpy()} ({len(traj)-1} steps)")

fig3d.update_layout(
    title=f"Torus Hopfield dynamics ({mode}, β={beta})",
    scene=dict(
        xaxis_title="x", yaxis_title="y", zaxis_title="z",
        aspectmode="data",
    ),
    width=900, height=750,
    legend=dict(x=0.01, y=0.99),
)
path_3d = out_dir / "torus_3d_trajectories.html"
fig3d.write_html(str(path_3d))
print(f"Saved {path_3d}")

save_json({"patterns": int(X.shape[1]), "trajectories": traj_records},
          out_dir / "stats.json")

print(f"\nAll outputs in: {out_dir}")
