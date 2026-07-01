"""Modern (continuous) Hopfield network -- unified class.

A single class with the retrieval ``update``, the Lyapunov ``energy``, and two
on-manifold walks (``geodesic_walk`` orthogonal to the gradient; ``manifold_walk``
through the Hessian's tangent eigenspace, with optional retraction).

Layout is BATCH-FIRST: patterns are the rows of ``X`` with shape ``(N, d)`` and
queries are ``(d,)`` or ``(B, d)``. The experiments in this repo store patterns
column-major as ``(d, N)``, so build the network with ``ModernHopfield(X.T, ...)``.

Two similarity measures are supported, selected with ``similarity``:

    "dot"        s_i = x_i · xi               (Ramsauer et al. dot-product energy)
    "euclidean"  s_i = -1/2 ||xi - x_i||^2    (squared-distance / Gaussian kernel)

Update rule (both modes share ``xi_new = softmax(beta * s) X``):
    dot:        logits = beta * xi X^T
    euclidean:  logits = -beta/2 * ||xi - x_i||^2

Reference: Ramsauer et al., "Hopfield Networks is All You Need",
arXiv:2008.02217 (2020).
"""

from __future__ import annotations

import torch
from torch import Tensor


class ModernHopfield:
    """Continuous modern Hopfield network with selectable similarity measure.

    Args:
        patterns: stored patterns as rows, shape ``(N, d)``.
        beta: inverse temperature of the softmax (sharpness of retrieval).
        similarity: ``"dot"`` for dot-product or ``"euclidean"`` for squared
            Euclidean distance.

    All internal computation is done in ``float64`` (matching the reference) and
    results are cast back to the dtype of the query.
    """

    def __init__(self, patterns: Tensor, beta: float = 1.0, similarity: str = "dot"):
        if similarity not in ("dot", "euclidean"):
            raise ValueError(
                f"similarity must be 'dot' or 'euclidean', got {similarity!r}"
            )
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be (N, d), got shape {tuple(patterns.shape)}")
        self.X = patterns.double()           # (N, d)
        self.beta = float(beta)
        self.similarity = similarity

    @property
    def num_patterns(self) -> int:
        """Number of stored patterns ``N``."""
        return self.X.shape[0]

    @property
    def dim(self) -> int:
        """Pattern dimensionality ``d``."""
        return self.X.shape[1]

    # ── internals ────────────────────────────────────────────────────────────
    @staticmethod
    def _as_batch(xi: Tensor) -> tuple[Tensor, bool]:
        """Coerce ``xi`` to ``(B, d)`` double; return (xi, was_single_vector)."""
        if xi.ndim == 1:
            return xi.double().unsqueeze(0), True
        return xi.double(), False

    def _logits(self, xi: Tensor) -> Tensor:
        """Similarity logits ``beta * s_i``, shape ``(B, N)`` for ``xi`` of ``(B, d)``."""
        if self.similarity == "euclidean":
            # ||xi - x_i||^2 = ||xi||^2 - 2 xi·x_i + ||x_i||^2
            xi_sq = (xi ** 2).sum(dim=1, keepdim=True)           # (B, 1)
            x_sq = (self.X ** 2).sum(dim=1).unsqueeze(0)         # (1, N)
            cross = xi @ self.X.T                                # (B, N)
            dist_sq = xi_sq - 2 * cross + x_sq                   # (B, N)
            return -0.5 * self.beta * dist_sq
        return self.beta * (xi @ self.X.T)                       # (B, N)

    # ── public API ───────────────────────────────────────────────────────────
    def update(self, xi: Tensor) -> Tensor:
        """One synchronous retrieval step ``xi_new = softmax(beta * s) X``.

        Accepts a single query ``(d,)`` or a batch ``(B, d)`` and returns the
        same shape, in the query's dtype.
        """
        xi_b, single = self._as_batch(xi)
        w = torch.softmax(self._logits(xi_b), dim=1)            # (B, N)
        out = w @ self.X                                        # (B, d)
        out = out.squeeze(0) if single else out
        return out.to(xi.dtype)

    def energy(self, xi: Tensor) -> Tensor:
        """Hopfield energy ``E(xi)`` (the Lyapunov function for ``update``).

        Returns a scalar tensor for a single query ``(d,)`` or a ``(B,)`` tensor
        for a batch ``(B, d)``.
        """
        xi_b, single = self._as_batch(xi)
        xi_norm_sq = (xi_b ** 2).sum(dim=1)                     # (B,)

        if self.similarity == "euclidean":
            b = -0.5 * (self.X ** 2).sum(dim=1)                 # (N,)
            z = xi_b @ self.X.T + b[None, :]                    # (B, N)
            lse = (1.0 / self.beta) * torch.logsumexp(self.beta * z, dim=1)
            E = 0.5 * xi_norm_sq - lse
        else:
            z = xi_b @ self.X.T                                 # (B, N)
            lse = (1.0 / self.beta) * torch.logsumexp(self.beta * z, dim=1)
            N = self.num_patterns
            M = self.X.norm(dim=1).max()
            log_N = torch.log(torch.tensor(float(N), dtype=torch.float64))
            E = -lse + 0.5 * xi_norm_sq + (1.0 / self.beta) * log_N + 0.5 * M ** 2

        E = E.squeeze(0) if single else E
        return E.to(xi.dtype)

    def run(
        self,
        xi_init: Tensor,
        max_steps: int = 200,
        tol: float = 1e-7,
    ) -> Tensor:
        """Iterate ``update`` from ``xi_init`` until convergence.

        Returns the trajectory of shape ``(T, d)`` for a single query, including
        the starting point, stopping early once the step size drops below ``tol``.
        """
        xi = xi_init.clone()
        traj = [xi.clone()]
        for _ in range(max_steps):
            xi_new = self.update(xi)
            traj.append(xi_new.clone())
            if (xi_new - xi).norm() < tol:
                break
            xi = xi_new
        return torch.stack(traj)

    def energy_grad(self, xi: Tensor) -> Tensor:
        """Gradient ``∇E(xi)`` of the energy at a single query ``(d,)``.

        For both similarity measures the Hopfield energy gradient reduces to
        ``xi - update(xi)``: the softmax weights inside the energy's log-sum-exp
        are exactly those of the retrieval step, and the constant terms vanish.
        """
        return xi - self.update(xi)

    def geodesic_walk(
        self,
        xi: Tensor,
        step_size: float,
        steps: int,
        direction: Tensor | None = None,
        eps: float = 1e-12,
    ) -> Tensor:
        """On-manifold walk: step orthogonally to the energy gradient.

        ``∇E`` points across the attractor valley (off the stored-pattern
        manifold); moving orthogonal to it keeps the energy ~constant and so
        follows the manifold (a geodesic-like, on-manifold path). The gradient
        and the orthogonal direction are recomputed at every step.

        Args:
            xi: starting state ``(d,)``.
            step_size: distance moved along the (unit) orthogonal direction per step.
            steps: number of steps to take.
            direction: initial tangent hint ``(d,)``. In ``d > 2`` the orthogonal
                complement of the gradient is not unique, so a seed is required;
                it is re-orthogonalized against the gradient (parallel transport)
                each step. In ``d == 2`` the orthogonal vector is unique and is
                derived from the gradient (90 deg rotation) when not given.

        Returns the trajectory of shape ``(steps + 1, d)`` including ``xi``.
        """
        x = xi.clone()

        if direction is not None:
            d = direction.to(x)
        elif self.dim == 2:
            g0 = self.energy_grad(x)
            d = torch.stack([-g0[1], g0[0]])  # 90 deg rotation of the gradient
        else:
            raise ValueError("geodesic_walk needs an initial `direction` for dim > 2")
        d = d / d.norm().clamp_min(eps)

        traj = [x.clone()]
        for _ in range(steps):
            g = self.energy_grad(x)
            gn = g.norm()
            if gn > eps:
                ghat = g / gn
                d = d - (d @ ghat) * ghat  # project onto the level set (orthogonal to grad)
            nd = d.norm()
            if nd < eps:
                break  # gradient and direction collapsed; nowhere tangent to go
            d = d / nd
            x = x + step_size * d
            traj.append(x.clone())
        return torch.stack(traj)

    def _attention(self, xi: Tensor) -> tuple[Tensor, Tensor]:
        """Softmax weights ``p`` ``(N,)`` and retrieval ``mu = update(xi)`` ``(d,)``, in double."""
        xi_b, _ = self._as_batch(xi)                       # (1, d)
        p = torch.softmax(self._logits(xi_b), dim=1).squeeze(0)  # (N,)
        return p, p @ self.X                               # (N,), (d,)

    def hessian(self, xi: Tensor) -> Tensor:
        """Energy Hessian ``∇²E(xi)`` at a single query ``(d,)`` (``(d, d)``, double).

        ``∇²E = I - J_update = I - beta * Cov_p(X)`` for both similarity measures,
        where ``Cov_p = sum_i p_i x_i x_i^T - mu mu^T`` is the attention-weighted
        covariance of the stored patterns. Its small-eigenvalue eigenvectors span
        the manifold's tangent space; the large ones span the off-manifold normals.
        """
        p, mu = self._attention(xi)
        cov = (self.X * p.unsqueeze(1)).T @ self.X - torch.outer(mu, mu)  # (d, d)
        return torch.eye(self.dim, dtype=cov.dtype, device=cov.device) - self.beta * cov

    def _tangent_count(self, h_evals: Tensor, rel_threshold: float) -> int:
        """Number of significant tangent directions from ascending Hessian eigenvalues.

        ``H = I - beta * Cov`` so the attention-weighted variance along each
        eigenvector is ``(1 - lambda_H) / beta``. The manifold (tangent) directions
        are those whose variance exceeds ``rel_threshold`` times the largest -- the
        numerical rank of the local neighborhood.
        """
        spread = ((1.0 - h_evals) / self.beta).clamp_min(0.0)  # local variances
        top = spread.max()
        if top <= 0:
            return 1  # attention collapsed onto one pattern; no resolvable spread
        return int((spread > rel_threshold * top).sum().item())

    def tangent_dim(self, xi: Tensor, rel_threshold: float = 0.05) -> int:
        """Estimate the local manifold (tangent) dimension at ``xi``.

        Counts the eigen-directions of the attention-weighted covariance whose
        variance is more than ``rel_threshold`` of the largest (equivalently, the
        Hessian eigenvalues sitting well below 1).
        """
        return self._tangent_count(torch.linalg.eigvalsh(self.hessian(xi)), rel_threshold)

    def manifold_walk(
        self,
        xi: Tensor,
        step_size: float,
        steps: int,
        direction: Tensor | None = None,
        k: int | None = None,
        rel_threshold: float = 0.05,
        retract: float = 0.0,
        eps: float = 1e-12,
        return_dims: bool = False,
    ) -> Tensor | tuple[Tensor, list[int]]:
        """On-manifold walk through the Hessian's low-curvature (tangent) eigenspace.

        Unlike :meth:`geodesic_walk` (which only removes the single steepest
        direction), this steps inside the span of the smallest-eigenvalue
        eigenvectors of ``∇²E`` -- the flat valley-floor directions that locally
        approximate the stored-pattern manifold's tangent space. The eigenspace is
        recomputed at every step.

        Args:
            xi: starting state ``(d,)``.
            step_size: distance moved along the (unit) tangent per step.
            steps: number of steps to take.
            direction: initial tangent hint ``(d,)``; projected onto the tangent
                eigenspace each step. If ``None``, the flattest eigenvector is used.
            k: manifold dimension -- number of tangent (bottom) eigenvectors to span.
                If ``None``, it is auto-detected each step via :meth:`tangent_dim`.
            rel_threshold: auto-detection sensitivity (used only when ``k is None``).
            retract: predictor-corrector strength in ``[0, 1]``. After each tangent
                (predictor) step, pull back toward the manifold by ``retract`` of a
                retrieval step, ``x += retract * (update(x) - x)``, i.e. a partial
                energy descent. ``0`` disables it; small values keep a curved
                manifold from drifting off; ``1`` is a full retrieval (will stall
                the walk at an attractor).
            return_dims: also return the tangent dimension used at each step.

        Returns the trajectory of shape ``(steps + 1, d)`` including ``xi``, or
        ``(trajectory, dims)`` with one tangent dimension per step if ``return_dims``.
        """
        x = xi.clone()
        prev: Tensor | None = None
        traj = [x.clone()]
        dims: list[int] = []
        for _ in range(steps):
            # Ascending eigenvalues -> the bottom eigenvectors are the tangent basis.
            evals, evecs = torch.linalg.eigh(self.hessian(x))
            kk = k if k is not None else self._tangent_count(evals, rel_threshold)
            basis = evecs[:, :kk]                           # (d, kk)
            if direction is None:
                t = basis[:, 0]                             # flattest tangent
            else:
                t = basis @ (basis.T @ direction.double())  # project seed onto tangent span
            if prev is not None and t @ prev < 0:
                t = -t                                      # keep walking one way
            nt = t.norm()
            if nt < eps:
                break
            dims.append(kk)
            t = t / nt
            x = x + step_size * t.to(x.dtype)            # predictor: tangent step
            if retract > 0.0:                            # corrector: pull back onto M
                x = x + retract * (self.update(x) - x)
            traj.append(x.clone())
            prev = t
        result = torch.stack(traj)
        return (result, dims) if return_dims else result
