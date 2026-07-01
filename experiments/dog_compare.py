"""
Compare torus Hopfield dynamics with and without DoG activation, same starts.
  blue  = no DoG (plain Gaussian softmax)
  red   = DoG center-surround on logits
Near starts settle on the manifold either way; far starts collapse to the
center under DoG (squashed/weak surround weighting) while plain still pulls in.
"""
import sys
from pathlib import Path

import torch
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent))
from runs import run_dir, save_json

# ── params ───────────────────────────────────────────────────────────────────
N_theta, N_phi = 40, 40
R, r = 2.0, 0.8
beta = 8.0
noise_std = 0.05
max_steps, tol = 200, 1e-7

dog_beta = 150.0   # higher gain → spikier softmax
dog_warmup = 1     # hybrid: first N steps plain Gaussian, then DoG
dog_sigma1, dog_sigma2, dog_c = 0.4, 3.0, 0.5   # narrow σ1 → tall thin center lobe

config = {"N_theta": N_theta, "N_phi": N_phi, "R": R, "r": r, "beta": beta,
          "noise_std": noise_std, "max_steps": max_steps, "tol": tol,
          "dog_beta": dog_beta, "dog_warmup": dog_warmup, "dog_sigma1": dog_sigma1,
          "dog_sigma2": dog_sigma2, "dog_c": dog_c}

torch.manual_seed(42)

out_dir = run_dir("dog_compare")
save_json(config, out_dir / "config.json")


# ── torus geometry (equal-area sampling, same as torus.py) ───────────────────
def torus_point(theta, phi):
    x = (R + r * torch.cos(phi)) * torch.cos(theta)
    y = (R + r * torch.cos(phi)) * torch.sin(theta)
    z = r * torch.sin(phi)
    return torch.stack([x, y, z], dim=0)


golden = torch.pi * (3.0 - 5.0 ** 0.5)
phi_centers = (torch.arange(N_phi) + 0.5) * (2 * torch.pi / N_phi)
theta_list, phi_list = [], []
for k, phi_i in enumerate(phi_centers):
    circ = (R + r * torch.cos(phi_i)) / R
    n_ring = max(1, int(round(N_theta * circ.item())))
    theta_list.append(torch.arange(n_ring) * (2 * torch.pi / n_ring) + k * golden)
    phi_list.append(phi_i.expand(n_ring))
X = torus_point(torch.cat(theta_list), torch.cat(phi_list))
X = X + noise_std * torch.randn_like(X)
X_d = X.double()
print(f"Sampled {X.shape[1]} patterns")


# ── dynamics ─────────────────────────────────────────────────────────────────
def update(xi, use_dog):
    xi_d = xi.double()
    d2 = (X_d.T - xi_d.unsqueeze(0)).pow(2).sum(1)
    if use_dog:
        g1 = torch.exp(-d2 / (2 * dog_sigma1 ** 2))
        g2 = torch.exp(-d2 / (2 * dog_sigma2 ** 2))
        logits = dog_beta * (g1 - dog_c * g2)
    else:
        logits = -0.5 * beta * d2
    w = torch.softmax(logits, dim=0)
    return (X_d @ w).float()


# mode: "plain" (never DoG), "dog" (always), "hybrid" (plain warmup then DoG)
def run(xi_init, mode):
    xi = xi_init.clone().float()
    traj = [xi.clone()]
    for step in range(max_steps):
        if mode == "plain":
            use_dog = False
        elif mode == "dog":
            use_dog = True
        else:  # hybrid
            use_dog = step >= dog_warmup
        xi_new = update(xi, use_dog)
        traj.append(xi_new.clone())
        if (xi_new - xi).norm() < tol:
            break
        xi = xi_new
    return torch.stack(traj).numpy()


# ── start points: near manifold + far away ───────────────────────────────────
near_starts = [
    torus_point(torch.tensor(0.3), torch.tensor(0.5)) + 0.3 * torch.randn(3),
    torus_point(torch.tensor(2.5), torch.tensor(1.8)) + 0.4 * torch.randn(3),
    torus_point(torch.tensor(4.5), torch.tensor(4.0)) + 0.25 * torch.randn(3),
]
far_starts = [
    torch.tensor([4.5, 4.5, 3.0]),    # well outside the tube
    torch.tensor([0.15, 0.10, 0.05]), # near the hole center
    torch.tensor([-5.0, 1.0, -3.0]),  # far opposite side
]
starts = [("near", s) for s in near_starts] + [("far", s) for s in far_starts]


# ── plot ─────────────────────────────────────────────────────────────────────
n_render = 80
theta_r = torch.linspace(0, 2 * torch.pi, n_render)
phi_r = torch.linspace(0, 2 * torch.pi, n_render)
tm, pm = torch.meshgrid(theta_r, phi_r, indexing="ij")
x_mesh = (R + r * torch.cos(pm)) * torch.cos(tm)
y_mesh = (R + r * torch.cos(pm)) * torch.sin(tm)
z_mesh = r * torch.sin(pm)

fig = go.Figure()
fig.add_trace(go.Surface(
    x=x_mesh.numpy(), y=y_mesh.numpy(), z=z_mesh.numpy(),
    opacity=0.15, colorscale=[[0, "lightgray"], [1, "lightgray"]],
    showscale=False, hoverinfo="skip", name="torus"))
fig.add_trace(go.Scatter3d(
    x=X[0].numpy(), y=X[1].numpy(), z=X[2].numpy(), mode="markers",
    marker=dict(size=1.5, color="black", opacity=0.35), name="patterns"))

leg_seen = set()
records = []
modes = [("plain", "royalblue", "no DoG"),
         ("dog", "crimson", "DoG"),
         ("hybrid", "green", f"hybrid (warmup {dog_warmup})")]
for kind, s in starts:
    for m, col, name in modes:
        t = run(s, m)
        fig.add_trace(go.Scatter3d(
            x=t[:, 0], y=t[:, 1], z=t[:, 2], mode="lines",
            line=dict(color=col, width=4),
            name=name, legendgroup=name,
            showlegend=name not in leg_seen))
        leg_seen.add(name)
        # end marker
        fig.add_trace(go.Scatter3d(
            x=[t[-1, 0]], y=[t[-1, 1]], z=[t[-1, 2]], mode="markers",
            marker=dict(size=6, color=col, symbol="diamond"),
            showlegend=False))
    # shared start marker (black), label near/far
    sp = s.numpy()
    fig.add_trace(go.Scatter3d(
        x=[sp[0]], y=[sp[1]], z=[sp[2]], mode="markers",
        marker=dict(size=5, color="black", symbol="circle",
                    line=dict(color="white", width=1)),
        name="start", legendgroup="start",
        showlegend="start" not in leg_seen))
    leg_seen.add("start")
    plain_fp, dog_fp, hybrid_fp = (run(s, m)[-1] for m in ("plain", "dog", "hybrid"))
    print(f"  {kind:>4} start {sp.round(2)} | "
          f"plain→{plain_fp.round(2)} | dog→{dog_fp.round(2)} | hybrid→{hybrid_fp.round(2)}")
    records.append({"kind": kind, "start": sp.tolist(), "plain": plain_fp.tolist(),
                    "dog": dog_fp.tolist(), "hybrid": hybrid_fp.tolist()})

fig.update_layout(
    title=f"DoG vs no-DoG (β={beta}, dog_β={dog_beta}) — blue=no DoG, red=DoG",
    scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
    width=950, height=800, legend=dict(x=0.01, y=0.99))
path = out_dir / "dog_compare_3d.html"
fig.write_html(str(path))
print(f"Saved {path}")

save_json({"patterns": int(X.shape[1]), "trajectories": records},
          out_dir / "stats.json")
