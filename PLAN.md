# Manifold World Model — Experiment Plan

*Living document. Last updated 2026-07-23. Keep this updated as experiments run.*

## Overarching goal

Build a **world model whose actions are walks on a learned manifold**. Two
mechanisms, developed earlier in this repo:

- **Retraction** — a modern-Hopfield-network (attention-like MHF) update that
  pulls a latent point back onto the memorized manifold. `hopfield.py`.
- **Walk** — move a *distance* along an *oriented tangent direction*, then
  retract. Originally a VDM (vector-diffusion-maps) transport frame; now a
  **learned section** `g` (an MLP tangent field) developed for the WM experiment
  (`experiments/learned_section.py`, `vdm_frame_field.py`, `vdm_transport_glyphs.py`).

**Validation philosophy:** constrain to simple, interpretable environments and
raise complexity *slowly*, so each mechanism is validated in isolation before
stacking. Start with the circle (S¹), then the two-knob torus (T²), etc.

## The walk mechanism (what `g` is)

At latent `z`: the memory gives a stop-grad tangent projector `P(z) = Q Qᵀ`
(rank = manifold's intrinsic dim, from the top eigen/singular vectors of the
attention-weighted slot covariance). `P` gives the tangent *subspace* but not an
*orientation* (eigenvectors are sign-/basis-ambiguous). The **learned section**
`g(z)` is an MLP vector field; `e = P g(z)` projects it into the tangent space,
inheriting a definite orientation → a walkable tangent frame. Step:
`z' = Ret(z + Σ_i a_i(u)·e_i)`.

**Why global coherence emerges (the core hypothesis):** the step coefficients
`a(u)` depend on the **action alone** (state-independent). A fixed `u→a` map can
only reproduce motion everywhere if the frame `[e_i]` never rotates/flips as you
move over the manifold — so a globally coherent frame is *forced* by the
prediction loss, with no consistency loss imposed. A soft frame loss
(`|e_i|≈1`, `e_i·e_j≈0`) fixes scale/conditioning while keeping `g` unnormalized
so orientation can heal through zero during training.

## Phase status

| phase | manifold | action | section rank | status |
|-------|----------|--------|--------------|--------|
| 1 | S¹ circle | scalar `u` | 1 | **DONE ✓** — coherence emerged (orient 1.0, \|cos\| 0.999) |
| 1b | high-dim latent + 1-D curve zoo | scalar `u` | 1 | **running / queued** |
| 2 | Tᴷ torus (K knobs) + S² | K-vector `u` | K | **built, queued** |

Phase-1 headline (`logs/2026-07-23_16-36-11_wm_s1/`): walk variant develops a
globally consistent section — `section_orientation_consistency = 1.0`,
`section_median_abs_cos = 0.9992`, winding 0.997, rollout@30 ≈ 0.094. Nothing in
training enforced consistency; it emerged. Baselines (retraction, free) match on
rollout but have no interpretable frame.

## Experiment matrix (current sweep)

### A. Rank-1 coherence vs latent dimension — `experiments/section_highdim.py`
- **Question:** does section coherence survive as `LATENT_DIM` ≫ manifold dim (1)?
- **Sweep:** `LATENT_DIM ∈ {3, 16, 64, 128}`, walk variant only, circle env,
  all other hyperparams = `wm_s1`'s. Non-invasive: imports `wm_s1`, overrides
  `LATENT_DIM`.
- **Metric:** `section_orientation_consistency`, `section_median_abs_cos`, winding,
  rollout@30.
- **Run:** `.venv/bin/python experiments/section_highdim.py`
- **Status:** ⏳ RUNNING (started 17:37, slow — per-step 128×128 eigh). Results
  written only at end → **rerun if PC was shut down mid-run.**
- **Result:** _TBD — paste from logs/<ts>_section_highdim/results.json_

### B. Rank-1 on 1-D curves of varying geometry — `experiments/section_manifolds.py`
- **Question:** does coherence hold for 1-D manifolds with high/variable curvature
  and non-planar embedding, all at D=128?
- **Manifolds:** circle → ellipse → wavy circle (3-fold curvature) → trefoil knot
  (non-planar, needs a genuine 3-D embedding), + trefoil at D=3 control.
- **Metric:** section orientation consistency, \|cos\|, winding, loop closure.
- **Run:** `.venv/bin/python experiments/section_manifolds.py`
- **Status:** ✅ built & smoke-tested. ⏳ NOT yet run for real (queued behind A to
  avoid CPU thrash).
- **Result:** _TBD_

### C. Rank-K on K-dim intrinsic manifolds — `experiments/torus_wm.py`
- **Question:** does the mechanism generalize to K-knob action spaces, and does
  coherence scale with intrinsic dimension?
- **Manifolds:** flat `T^K` (Clifford embedding) for **K = 2, 3, 4** — all
  parallelizable, so a global K-frame exists → coherence *should* hold; plus
  **S²** (K=2) — curved & **not** parallelizable (hairy-ball theorem) → no global
  frame exists → coherence *should* fail. S² is a **topology probe**: the
  mechanism should expose the obstruction, not paper over it.
- **New mechanism:** rank-K tangent frame via low-rank SVD (cheaper than eigh);
  section emits K raw fields → oriented K-frame; `a: ℝᴷ→ℝᴷ` state-independent;
  soft frame loss `Σ(|e_i|−1)² + Σ_{i<j}(e_i·e_j)²`.
- **Metrics:** `frame_plane_align` (spans true tangent space, →1), `frame_orient_
  consistency` (det-sign majority), `frame_const_align` (is the frame→truth map
  the *same* matrix everywhere → coherence), per-knob `cycle_windings`,
  `commutativity_err_rel` (do two knobs commute — abelian T² structure), rollout.
- **Run:** `.venv/bin/python experiments/torus_wm.py`
- **Status:** ✅ built & smoke-tested (K=2,3,4 + sphere all execute; windings sane;
  sphere polar winding already ≠ ±1). ⏳ NOT yet run for real.
- **Result:** _TBD_

## How to resume after shutdown

1. Rerun A, B, C in order (they serialize on CPU; each is heavy at D=128).
   Consider lowering `STEPS` to ~5000 for a faster first pass, or run overnight.
2. Paste each `results.json` summary into the Result lines above and commit.
3. Then evaluate the hypotheses below.

## Open questions / next steps

- **Environment inputs for the torus task (undecided):** we want inputs that are
  non-trivial but don't over-complicate. Plan: start with *direct state* obs
  (current: random linear map of the manifold coordinates + noise), then a
  slightly harder observation. Decide the harder obs after T² validates.
- Does `frame_const_align` cleanly separate T^K (high) from S² (low)? If yes, the
  mechanism reads manifold topology — a strong interpretability result.
- Does coherence degrade with K (2→3→4)? Where does it break?
- If high-D rank-1 (A) stays at 1.0, the tangent extraction is robust to ambient
  dim → safe to push latent dim as high as needed for richer tasks.
- Longer horizon: BPTT depth, slot count vs intrinsic volume (currently
  196/512/900 for K=2/3/4).

## Key files
- `experiments/wm_s1.py` — Phase 1 (circle, 3 variants: walk/retraction/free).
- `experiments/section_highdim.py` — A.
- `experiments/section_manifolds.py` — B.
- `experiments/torus_wm.py` — C (rank-K).
- `hopfield.py`, `runs.py`, `visualization.py` — shared infra.
