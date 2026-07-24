"""Vector Diffusion Maps (VDM) frame field over a Modern Hopfield manifold.

This is a direct extension of :mod:`hopfield`. A :class:`ModernHopfield` already
defines a manifold ``M`` as the attractor set of its retrieval dynamics, and it
already computes, at any query, the attention-weighted covariance of the stored
patterns

    C(x) = Xi (diag(p) - p p^T) Xi^T,     p = softmax(beta * s(x)),

whose top eigenvectors span the local tangent space (this is exactly the ``cov``
inside :meth:`ModernHopfield.hessian`, since ``H = I - beta * C``). VDM stitches
those per-point tangent frames into a single globally consistent *frame field*
by diffusing orthogonal alignments across a neighborhood graph and reading off
the smoothest sections as the top eigenvectors of a block matrix.

Conventions follow the rest of the repo: points and patterns are row-major, so a
point cloud is ``(n, p)`` and the Hopfield patterns are ``hop.X`` of shape
``(N, p)`` (the reference's ``Xi in R^{p x N}`` is ``hop.X.T``). ``p`` is the
ambient dimension (``hop.dim``), ``d`` the intrinsic manifold dimension.

The retraction ``R`` used by the walk is the Hopfield update itself
(:meth:`ModernHopfield.update`) -- the same on-manifold projection the denoising
experiments rely on.

Everything is computed in ``float64``. The sparse ``nd x nd`` eigenproblem uses
``scipy.sparse.linalg.eigsh`` (Lanczos); the rest is torch.

Reference algorithm: Singer & Wu, "Vector Diffusion Maps and the Connection
Laplacian", Comm. Pure Appl. Math. 65 (2012). The implementation reference this
follows is the "VDM frame field" note bundled with this repo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from torch import Tensor

from hopfield import ModernHopfield


def _polar(A: Tensor) -> Tensor:
    """Orthogonal polar factor of ``A`` via SVD: ``A = W S Z^T -> W Z^T``.

    For a tall ``(p, d)`` matrix this returns the closest ``(p, d)`` matrix with
    orthonormal columns; for square ``A`` it is the nearest orthogonal matrix.
    """
    W, _, Zh = torch.linalg.svd(A, full_matrices=False)
    return W @ Zh


@dataclass
class OffReferenceFrame:
    """Frame field extended to a point ``y`` not in the reference cloud (step 9).

    Attributes:
        E: orthonormalized ambient frame ``(p, d)`` (polar factor of ``F``).
        F: raw ambient frame ``[X_1(y) ... X_d(y)]`` ``(p, d)`` before polar.
        Q: tangent basis ``(p, d)`` at ``y`` from the Hopfield attention.
        u: intrinsic sections ``(m, d)`` -- ``tilde_u_l(y)`` per eigenfield.
        sigma_min: smallest singular value of ``F`` (frame degeneracy monitor).
    """

    E: Tensor
    F: Tensor
    Q: Tensor
    u: Tensor
    sigma_min: float


class VDMFrameField:
    """Build and query a VDM frame field on a Hopfield manifold.

    Args:
        hop: the :class:`ModernHopfield` whose attractor set is the manifold and
            whose attention defines the per-point tangent covariance. Its stored
            patterns are ``Xi = hop.X.T``.
        points: reference cloud ``x_1..x_n`` on ``M``, shape ``(n, p)``. Generate
            these by retracting random ambient points through ``hop.update`` (or
            ``hop.run``) so they lie on the manifold.
        d: intrinsic manifold dimension (fixed globally; adaptive ``d`` would
            break the ``Q_i^T Q_j`` alignments -- see the reference's pitfalls).
        m: number of eigenfields to keep (``m >= d``). Defaults to ``d + 6``.
        k: k-NN graph degree / cutoff (15-30 is the reference's comfortable range).
        eps: kernel bandwidth ``epsilon``. Defaults to ``eps_scale`` times the
            median squared distance to the ``k``-th neighbor.
        eps_scale: multiplier on the auto bandwidth (ignored if ``eps`` given).
            ``<1`` sharpens the kernel (more local), ``>1`` broadens it.
        weight: edge weight kernel -- ``"gaussian"`` (heat kernel
            ``exp(-||x_i-x_j||^2/eps)``) or ``"binary"`` (unweighted k-NN).

    After construction the useful attributes are:
        Q            frames, ``(n, p, d)``
        eigengap     ``mu_d / mu_{d+1}`` per point, ``(n,)`` (small = untrustworthy)
        eigenvalues  ``(m,)`` block-matrix spectrum, largest-algebraic first
        u            intrinsic sections ``u_l(i)``, ``(m, n, d)``
        fields       ambient fields ``X_l(x_i) = Q_i u_l(i)``, ``(m, n, p)``
        E            frame field, orthonormalized, ``(n, p, d)``
        frame_sigma_min  ``sigma_d(F_i)`` per point, ``(n,)`` (small = degenerate)
    """

    def __init__(
        self,
        hop: ModernHopfield,
        points: Tensor,
        d: int,
        m: int | None = None,
        k: int = 20,
        eps: float | None = None,
        eps_scale: float = 1.0,
        weight: str = "gaussian",
    ):
        if points.ndim != 2:
            raise ValueError(f"points must be (n, p), got {tuple(points.shape)}")
        if points.shape[1] != hop.dim:
            raise ValueError(
                f"points ambient dim {points.shape[1]} != hop.dim {hop.dim}"
            )
        if weight not in ("gaussian", "binary"):
            raise ValueError(f"weight must be 'gaussian' or 'binary', got {weight!r}")
        self.hop = hop
        self.points = points.double()
        self.n, self.p = self.points.shape
        self.d = int(d)
        if self.d > self.p:
            raise ValueError(f"intrinsic d={d} cannot exceed ambient p={self.p}")
        self.m = int(m) if m is not None else self.d + 6
        self.k = int(k)
        self._eps_scale = float(eps_scale)
        self._weight = weight

        # Xi = hop.X.T is (p, N); keep the (N, p) row-major copy for cheap batched
        # attention and centroid products.
        self._XiT = hop.X.double()                       # (N, p)  == Xi^T

        self._build_frames()
        self._build_graph(eps)
        self._build_alignments()
        self._normalize_density()
        self._assemble_and_solve()
        self._build_frame_field()

    # ── step 1: frames ────────────────────────────────────────────────────────
    def _attention(self, pts: Tensor) -> Tensor:
        """Softmax attention weights ``p_i`` for a batch of queries ``(B, p) -> (B, N)``.

        Uses the Hopfield's own similarity (``dot`` or ``euclidean``) so the frame
        is consistent with the manifold that same network defines.
        """
        return torch.softmax(self.hop._logits(pts), dim=1)

    def _frames_for(self, pts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Tangent frames for a batch of points ``(B, p)``.

        Returns ``(Q, gap, sigma)`` where ``Q`` is ``(B, p, d)`` (top-``d`` left
        singular vectors of the centered, ``sqrt(p)``-weighted pattern matrix --
        never forming ``C_i``), ``gap`` is the eigengap ``mu_d / mu_{d+1}`` and
        ``sigma`` the leading singular values ``(B, min(p, N))``.
        """
        P = self._attention(pts)                          # (B, N)
        centroids = P @ self._XiT                         # (B, p)   mu_i = Xi p_i
        B = pts.shape[0]
        Q = torch.empty(B, self.p, self.d, dtype=torch.float64)
        gap = torch.empty(B, dtype=torch.float64)
        sig = torch.empty(B, min(self.p, self._XiT.shape[0]), dtype=torch.float64)
        for i in range(B):
            sp = P[i].clamp_min(0).sqrt()                 # (N,)
            # centered, weighted patterns: columns sqrt(p_a) (xi_a - mu_i)
            Bi = (self._XiT - centroids[i]).T * sp        # (p, N)
            U, S, _ = torch.linalg.svd(Bi, full_matrices=False)
            Q[i] = U[:, : self.d]
            sig[i, : S.shape[0]] = S
            mu = S ** 2                                    # eigenvalues of C_i
            denom = mu[self.d] if mu.shape[0] > self.d else mu.new_zeros(())
            gap[i] = (mu[self.d - 1] / denom) if denom > 0 else torch.inf
        return Q, gap, sig

    def _build_frames(self) -> None:
        self.Q, self.eigengap, _ = self._frames_for(self.points)

    # ── step 2: neighborhood graph ─────────────────────────────────────────────
    def _build_graph(self, eps: float | None) -> None:
        d2 = torch.cdist(self.points, self.points) ** 2   # (n, n) squared distances
        d2.fill_diagonal_(torch.inf)                      # no self loops
        knn_d2, knn_idx = torch.topk(d2, self.k, largest=False)  # (n, k)

        if eps is None:
            eps = self._eps_scale * float(knn_d2[:, -1].median())  # scaled median dist^2 to k-th nn
        self.eps = eps

        if self._weight == "binary":
            w = torch.ones_like(knn_d2)                   # unweighted k-NN adjacency
        else:
            w = torch.exp(-knn_d2 / eps)                  # Gaussian heat kernel
        rows = torch.arange(self.n).repeat_interleave(self.k).numpy()
        cols = knn_idx.reshape(-1).numpy()
        data = w.reshape(-1).numpy()
        W = coo_matrix((data, (rows, cols)), shape=(self.n, self.n)).tocsr()
        W = (W + W.T) * 0.5                               # symmetrize
        W.setdiag(0.0)
        W.eliminate_zeros()
        self.W = W

    # ── step 3: pairwise alignments ────────────────────────────────────────────
    def _build_alignments(self) -> None:
        """Orthogonal alignment ``O_ij = polar(Q_i^T Q_j)`` on each upper-triangle edge.

        Only the upper triangle is computed; ``O_ji = O_ij^T``. ``sigma_d`` of the
        overlap ``Q_i^T Q_j`` is recorded per edge -- values ``<< 1`` mean the two
        tangent planes are nearly orthogonal and the edge is untrustworthy.
        """
        Wu = csr_matrix(np.triu(self.W.toarray(), k=1)) if self.n < 4000 else self.W
        coo = Wu.tocoo()
        self._O: dict[tuple[int, int], Tensor] = {}
        min_sigma_d = torch.inf
        for i, j in zip(coo.row.tolist(), coo.col.tolist()):
            if i >= j:
                continue
            M = self.Q[i].T @ self.Q[j]                   # (d, d)
            U, S, Zh = torch.linalg.svd(M)
            self._O[(i, j)] = U @ Zh
            min_sigma_d = min(min_sigma_d, float(S[-1]))
        self.min_edge_sigma_d = min_sigma_d

    def O(self, i: int, j: int) -> Tensor:
        """Alignment ``O_ij`` for any ordered pair on an edge (``O_ji = O_ij^T``)."""
        if (i, j) in self._O:
            return self._O[(i, j)]
        if (j, i) in self._O:
            return self._O[(j, i)].T
        raise KeyError(f"no edge ({i}, {j})")

    # ── step 4: density normalization (alpha = 1) ──────────────────────────────
    def _normalize_density(self) -> None:
        deg0 = np.asarray(self.W.sum(axis=1)).ravel()     # (n,)
        Dinv = 1.0 / deg0
        # w1_ij = w_ij / (deg0_i deg0_j)
        W1 = self.W.multiply(Dinv[:, None]).multiply(Dinv[None, :]).tocsr()
        deg1 = np.asarray(W1.sum(axis=1)).ravel()
        self.deg0 = torch.from_numpy(deg0)
        self.deg1 = torch.from_numpy(deg1)
        # symmetric normalized scalar adjacency  S_hat = D1^{-1/2} W1 D1^{-1/2}
        d1inv_sqrt = 1.0 / np.sqrt(deg1)
        self._Shat = W1.multiply(d1inv_sqrt[:, None]).multiply(d1inv_sqrt[None, :]).tocsr()

    # ── step 5-6: block assembly and eigendecomposition ────────────────────────
    def _assemble_and_solve(self) -> None:
        d = self.d
        Shat = self._Shat.tocoo()
        rows_all, cols_all, data_all = [], [], []
        ar = np.arange(d)
        for i, j, s in zip(Shat.row, Shat.col, Shat.data):
            if i >= j:
                continue
            Oij = self.O(int(i), int(j)).numpy() * s      # (d, d) block for (i, j)
            # block (i, j)
            br = (i * d + ar)[:, None].repeat(d, 1).ravel()
            bc = (j * d + ar)[None, :].repeat(d, 0).ravel()
            rows_all.append(br); cols_all.append(bc); data_all.append(Oij.ravel())
            # block (j, i) = block(i, j)^T
            rows_all.append(bc); cols_all.append(br); data_all.append(Oij.T.ravel())

        nd = self.n * d
        S = coo_matrix(
            (np.concatenate(data_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
            shape=(nd, nd),
        ).tocsr()
        S = (S + S.T) * 0.5                               # numerical symmetrization
        self.S = S

        # Lanczos: top-m by algebraic value. A fixed starting vector makes the
        # result reproducible -- otherwise eigsh draws v0 from numpy's global RNG,
        # and inside a degenerate block (generic here) the returned eigenvector
        # gauge would change run to run.
        v0 = np.random.default_rng(0).standard_normal(nd)
        vals, vecs = eigsh(S, k=self.m, which="LA", v0=v0)
        order = np.argsort(vals)[::-1]                    # largest algebraic first
        vals = vals[order]
        vecs = vecs[:, order]
        self.eigenvalues = torch.from_numpy(vals.copy())
        # v_l(i) is the d-block of eigenvector l at point i; u_l(i) = v_l(i)/sqrt(deg1_i)
        V = torch.from_numpy(vecs.copy()).reshape(self.n, d, self.m)  # (n, d, m)
        inv_sqrt_deg1 = self.deg1.rsqrt()[:, None, None]             # (n, 1, 1)
        u = (V * inv_sqrt_deg1).permute(2, 0, 1).contiguous()        # (m, n, d)
        self.u = u
        # ambient fields X_l(x_i) = Q_i u_l(i)
        self.fields = torch.einsum("nps,lns->lnp", self.Q, u)        # (m, n, p)

    # ── step 7: frame field ────────────────────────────────────────────────────
    def _build_frame_field(self) -> None:
        F = self.fields[: self.d].permute(1, 2, 0).contiguous()      # (n, p, d)
        self.F = F
        E = torch.empty_like(F)
        sig = torch.empty(self.n, dtype=torch.float64)
        for i in range(self.n):
            W, S, Zh = torch.linalg.svd(F[i], full_matrices=False)
            E[i] = W @ Zh
            sig[i] = S[-1]                                # sigma_d(F_i)
        self.E = E
        self.frame_sigma_min = sig

    # ── step 9: off-reference extension ────────────────────────────────────────
    def frame_at(self, y: Tensor, delta: float = 1e-6) -> OffReferenceFrame:
        """Extend the frame field to an arbitrary ambient point ``y`` ``(p,)``.

        Computes ``Q_y`` from the attention, aligns it to each neighbor's frame,
        and interpolates the intrinsic sections with the connection-corrected
        Nystrom formula ``tilde_u_l(y) = (1/lambda_l) * <O_{y,j} u_l(j)>_j``,
        skipping eigenfields with ``|lambda_l| <= delta``. Returns the polar frame
        ``E_y`` used by :meth:`walk`.
        """
        y = y.double().reshape(-1)
        Qy, _, sig = self._frames_for(y[None, :])
        Qy = Qy[0]                                        # (p, d)

        # neighbors of y among the reference cloud
        d2 = ((self.points - y) ** 2).sum(1)             # (n,)
        knn_d2, knn_idx = torch.topk(d2, self.k, largest=False)
        wj = torch.exp(-knn_d2 / self.eps)               # (k,)
        wsum = wj.sum().clamp_min(1e-300)

        # weighted, connection-aligned average of neighbor sections, per eigenfield
        acc = torch.zeros(self.m, self.d, dtype=torch.float64)
        for w_j, j in zip(wj.tolist(), knn_idx.tolist()):
            Oyj = _polar(Qy.T @ self.Q[j])               # (d, d)
            acc += w_j * (self.u[:, j, :] @ Oyj.T)       # (m, d): O_{y,j} u_l(j)
        mean = acc / wsum                                # (m, d)

        lam = self.eigenvalues
        safe = lam.abs() > delta
        u_y = torch.zeros_like(mean)
        u_y[safe] = mean[safe] / lam[safe, None]         # divide by lambda_l

        F = (Qy @ u_y[: self.d].T)                       # (p, d) ambient frame
        E = _polar(F)
        return OffReferenceFrame(E=E, F=F, Q=Qy, u=u_y, sigma_min=float(sig[0, -1]))

    # ── step 8: walk ────────────────────────────────────────────────────────────
    def walk(self, x0: Tensor, c: Tensor, h: float, steps: int,
             transport: bool = True) -> Tensor:
        """Frame-field walk: follow the VDM frame in a fixed intrinsic direction.

        This is the reference's step 8 and the whole point of the frame field: a
        fixed ``c in R^d`` names a direction *relative to the frame*, and because
        the frame is globally consistent the walk keeps heading the same way
        across the manifold. That global consistency is exactly what
        :meth:`ModernHopfield.manifold_walk` lacks -- that walk moves inside the
        *local* Hessian tangent eigenspace (it knows the tangent plane but has no
        frame), so it cannot maintain a fixed intrinsic heading. Here each step is
        a predictor move ``tilde_x = x + h * E c`` (frame from :meth:`frame_at`)
        followed by the Hopfield retraction ``x <- R(tilde_x)``.

        ``transport`` controls how the heading is carried between frames:

          * ``True`` (default) -- carry the heading through the *connection*: the
            ambient direction is reprojected onto each new frame (discrete parallel
            transport). This follows the frame field consistently even though the
            raw eigenfield columns are gauge-arbitrary inside a degenerate block
            (the reference's gauge pitfall). Because a fixed direction in a
            connection-consistent frame is parallel, the path is also a geodesic --
            a by-product, not the goal.
          * ``False`` -- literal fixed ``c`` in the raw eigenfield frame. Correct
            only when the top-``d`` block is non-degenerate so ``E`` is genuinely
            parallel; under a degenerate block the gauge drifts and the path
            wanders (a live demonstration of the pitfall).

        Returns the trajectory ``(steps + 1, p)`` including ``x0``.
        """
        c = c.double().reshape(self.d)
        x = x0.double().reshape(self.p).clone()
        E = self.frame_at(x).E                            # (p, d)
        traj = [x.clone()]
        for _ in range(steps):
            direction = E @ c                             # ambient heading
            x = self.hop.update(x + h * direction).double()   # predictor + retraction
            E = self.frame_at(x).E
            if transport:
                # re-express the same ambient heading in the new tangent frame
                c = E.T @ direction
                c = c / c.norm().clamp_min(1e-12)
            traj.append(x.clone())
        return torch.stack(traj)

    # ── connection transport (gauge-invariant parallel field) ─────────────────
    def transport_field(self, base: int = 0, v0: Tensor | None = None
                        ) -> tuple[Tensor, Tensor]:
        """Parallel-transport a tangent vector from ``base`` across the graph.

        Spreads ``v0`` (an intrinsic ``(d,)`` vector in the ``base`` frame) over a
        BFS spanning tree using the connection ``O`` (``v_j = O_ji v_i``). This is
        the *gauge-invariant* way to build a parallel section: unlike a single raw
        eigenfield column ``E_i[:, l]`` -- which is arbitrary inside a degenerate
        block and looks random from point to point -- the transported field is
        globally consistent. On a flat / parallelizable manifold it is
        (path-independent and) genuinely parallel; where curvature is present it
        depends on the tree and carries the holonomy, and on a non-parallelizable
        manifold it must degenerate somewhere.

        Returns ``(v, P)``: intrinsic sections ``v`` ``(n, d)`` and the ambient
        field ``P_i = Q_i v_i`` ``(n, p)``.
        """
        from collections import deque

        if v0 is None:
            v0 = torch.zeros(self.d, dtype=torch.float64)
            v0[0] = 1.0
        v = torch.zeros(self.n, self.d, dtype=torch.float64)
        v[base] = v0.double()
        seen = [False] * self.n
        seen[base] = True
        rows = self.W.tolil().rows
        dq = deque([base])
        while dq:
            i = dq.popleft()
            for j in rows[i]:
                if not seen[j]:
                    seen[j] = True
                    v[j] = self.O(j, i) @ v[i]           # transport i-frame -> j-frame
                    dq.append(j)
        P = torch.einsum("npd,nd->np", self.Q, v)
        return v, P

    # ── validation ──────────────────────────────────────────────────────────────
    def spectrum_ok(self, tol: float = 1e-6) -> bool:
        """True iff every eigenvalue lies in ``[-1, 1]`` (up to ``tol``).

        A violation means the symmetrization or the density normalization is
        wrong -- ``S`` should be a symmetric normalized transition operator.
        """
        return bool((self.eigenvalues.abs() <= 1.0 + tol).all())

    def edge_smoothness(self, l: int) -> dict[str, float]:
        """Consistency of field ``l`` across edges (should be small, growing with ``lambda_l``).

        For each edge measures ``||X_l(x_j) - Q_j O_ji Q_i^T X_l(x_i)||``. Because
        ``Q_i`` is orthonormal this equals ``||u_l(j) - O_ji u_l(i)||`` in intrinsic
        coordinates. Returns mean / max / rms over edges.
        """
        vals = []
        for (i, j) in self._O:
            resid = self.u[l, j] - (self.O(i, j).T @ self.u[l, i])
            vals.append(float(resid.norm()))
        t = torch.tensor(vals)
        return {"mean": float(t.mean()), "max": float(t.max()),
                "rms": float((t ** 2).mean().sqrt())}

    def cycle_defect(self, max_triangles: int = 2000) -> dict[str, float]:
        """Holonomy check ``||O_ij O_jk O_ki - I||`` over triangles in the graph.

        Near zero on a flat / parallelizable manifold; grows with curvature. Large
        values with a bandwidth ``epsilon`` that is not obviously too big indicate
        the manifold genuinely is not parallelizable.
        """
        W = self.W.tolil()
        rows = W.rows
        I = torch.eye(self.d, dtype=torch.float64)
        defects = []
        for i in range(self.n):
            nbrs = [j for j in rows[i] if j > i]
            for a in range(len(nbrs)):
                for b in range(a + 1, len(nbrs)):
                    j, kk = nbrs[a], nbrs[b]
                    if kk not in rows[j]:
                        continue                          # need j-k edge to close
                    prod = self.O(i, j) @ self.O(j, kk) @ self.O(kk, i)
                    defects.append(float((prod - I).norm()))
                    if len(defects) >= max_triangles:
                        break
                if len(defects) >= max_triangles:
                    break
            if len(defects) >= max_triangles:
                break
        if not defects:
            return {"mean": float("nan"), "max": float("nan"), "count": 0}
        t = torch.tensor(defects)
        return {"mean": float(t.mean()), "max": float(t.max()), "count": len(defects)}

    def eigenvalue_multiplicities(self, atol: float = 4e-3) -> list[tuple[float, int]]:
        """Cluster the spectrum into (value, multiplicity) groups.

        Two consecutive eigenvalues join the same block when they are within
        ``atol`` of the block's running mean. Degenerate eigenvalues are generic
        (e.g. ``S^2`` has multiplicity 6 at the top). Individual fields inside a
        cluster are seed-dependent -- use the whole block. This just reports the
        block sizes for validation.
        """
        vals = self.eigenvalues.tolist()
        groups: list[list[float]] = []
        for v in vals:
            if groups and abs(v - float(np.mean(groups[-1]))) <= atol:
                groups[-1].append(v)
            else:
                groups.append([v])
        return [(float(np.mean(g)), len(g)) for g in groups]
