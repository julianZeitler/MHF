"""
Sweep DoG sharpness gain (dog_beta) on the torus Hopfield dynamics.
For each value: run a few trajectories, report whether they collapse to the
center (mean of all patterns) or settle onto the stored manifold.
"""
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from runs import run_dir, save_json

# ── geometry (same equal-area torus sampling as torus.py) ────────────────────
N_theta, N_phi = 40, 40
R, r = 2.0, 0.8
beta = 8.0
noise_std = 0.05
max_steps, tol = 200, 1e-7

# DoG params (dog_beta swept below)
dog_sigma1, dog_sigma2, dog_c = 1.0, 3.0, 0.5
dog_betas = [1, 5, 10, 25, 50, 100, 200, 400, 800]

config = {"N_theta": N_theta, "N_phi": N_phi, "R": R, "r": r, "beta": beta,
          "noise_std": noise_std, "max_steps": max_steps, "tol": tol,
          "dog_sigma1": dog_sigma1, "dog_sigma2": dog_sigma2, "dog_c": dog_c,
          "dog_betas": dog_betas}

torch.manual_seed(42)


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
    theta_ring = torch.arange(n_ring) * (2 * torch.pi / n_ring) + k * golden
    theta_list.append(theta_ring)
    phi_list.append(phi_i.expand(n_ring))
X = torus_point(torch.cat(theta_list), torch.cat(phi_list))
X = X + noise_std * torch.randn_like(X)
X_d = X.double()
center = X_d.mean(1)  # global mean ≈ torus center


def update(xi, dog_beta):
    xi_d = xi.double()
    d2 = (X_d.T - xi_d.unsqueeze(0)).pow(2).sum(1)
    if dog_beta is None:  # baseline: plain Gaussian logits
        logits = -0.5 * beta * d2
    else:
        g1 = torch.exp(-d2 / (2 * dog_sigma1 ** 2))
        g2 = torch.exp(-d2 / (2 * dog_sigma2 ** 2))
        logits = dog_beta * (g1 - dog_c * g2)
    w = torch.softmax(logits, dim=0)
    return (X_d @ w).float()


def run(xi_init, dog_beta):
    xi = xi_init.clone().float()
    for step in range(max_steps):
        xi_new = update(xi, dog_beta)
        if (xi_new - xi).norm() < tol:
            break
        xi = xi_new
    return xi_new, step + 1


starts = [
    torus_point(torch.tensor(0.3), torch.tensor(0.5)) + 0.3 * torch.randn(3),
    torus_point(torch.tensor(2.5), torch.tensor(1.8)) + 0.4 * torch.randn(3),
    torus_point(torch.tensor(4.5), torch.tensor(4.0)) + 0.25 * torch.randn(3),
]


def report(label, dog_beta):
    d_center, d_patt, steps = [], [], []
    for s in starts:
        fp, n = run(s, dog_beta)
        fp_d = fp.double()
        d_center.append((fp_d - center).norm().item())
        d_patt.append((X_d.T - fp_d).norm(dim=1).min().item())
        steps.append(n)
    dc = sum(d_center) / 3
    dp = sum(d_patt) / 3
    verdict = "COLLAPSE→center" if dc < 0.3 else (
        "on-manifold" if dp < 0.15 else "off-manifold")
    print(f"  {label:>14} | dist-center {dc:6.3f} | dist-nearest {dp:6.3f} "
          f"| steps {sum(steps)//3:>3} | {verdict}")
    return {"label": label, "dog_beta": dog_beta, "dist_center": dc,
            "dist_nearest": dp, "steps": sum(steps) // 3, "verdict": verdict}


print(f"Patterns: {X.shape[1]}   center≈{center.numpy().round(3)}\n")
print("  dog_beta        |   collapse metric  |  manifold metric   | steps | verdict")
sweep = [report("baseline", None)]
for db in dog_betas:
    sweep.append(report(f"dog_beta={db}", float(db)))

# ── outputs -> logs/<timestamp>_dog_sweep/ ───────────────────────────────────
out_dir = run_dir("dog_sweep")
save_json(config, out_dir / "config.json")
save_json({"patterns": int(X.shape[1]), "center": center.tolist(), "sweep": sweep},
          out_dir / "stats.json")
