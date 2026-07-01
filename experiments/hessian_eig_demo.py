"""
Demo: Hessian eigenvalues on the noisy circle.

The circle is a 1-D manifold in 2-D. At a point on the ring the energy Hessian
should have:
  - one SMALL/negative eigenvalue  -> tangent direction (along the ring)
  - one eigenvalue NEAR 1          -> normal direction  (off the ring)

We print the eigenpairs and compare the tangent eigenvector to the true tangent
(perpendicular to the radius) and the normal eigenvector to the true radius.
"""
import sys
import torch
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from hopfield import ModernHopfield

# ── same noisy circle as experiments/walks.py ────────────────────────────────
N = 180
beta = 3.0
r = 2.0
center = torch.tensor([1.0, 2.0])
noise_std = 0.12
seed = 0

torch.manual_seed(seed)
cx, cy = center
theta_vals = torch.linspace(0, 2 * np.pi, N + 1)[:-1]
radii = r + noise_std * torch.randn(N)
X = torch.stack([cx + radii * torch.cos(theta_vals),
                 cy + radii * torch.sin(theta_vals)], dim=1)  # (N, 2)

hop = ModernHopfield(X, beta=beta, similarity="euclidean")

# ── land cleanly on the ring with one retrieval step ─────────────────────────
xi_start = torch.tensor([cx + 0.6, cy + 0.4], dtype=torch.float32)
x = hop.update(xi_start)
print(f"point on ring:  {x.numpy().round(4)}   (dist to center = {(x-center).norm():.4f}, r = {r})")

# true geometry at this point
radial = (x - center) / (x - center).norm()          # normal (off-manifold)
tangent_true = torch.tensor([-radial[1], radial[0]])  # 90° rotation (along ring)

# ── Hessian eigendecomposition ───────────────────────────────────────────────
H = hop.hessian(x)
evals, evecs = torch.linalg.eigh(H)          # ascending
print(f"\nHessian =\n{H.numpy().round(4)}")
print("\n eigenvalue        variance=(1-λ)/β   |·tangent_true|   |·radial_true|   role")
for i in range(len(evals)):
    lam = evals[i].item()
    var = max(0.0, (1.0 - lam) / beta)
    vec = evecs[:, i]
    dot_t = abs(vec @ tangent_true.double()).item()
    dot_r = abs(vec @ radial.double()).item()
    role = "TANGENT (along ring)" if dot_t > dot_r else "NORMAL (off ring)"
    print(f"  {lam:+.5f}        {var:.5f}            {dot_t:.4f}           {dot_r:.4f}      {role}")

print(f"\nauto-detected tangent dim: {hop.tangent_dim(x)}  "
      f"(threshold 0.05; noise can thicken the ring to read 2)")
print(f"tangent dim at threshold 0.20: {hop.tangent_dim(x, rel_threshold=0.20)}")
