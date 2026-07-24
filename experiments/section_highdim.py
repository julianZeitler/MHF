"""Does the walk variant's learned section stay globally coherent as the latent
dimension grows far beyond the manifold's intrinsic dimension (1, a circle)?

At LATENT_DIM=3 the section g emerges perfectly consistent (orientation 1.0,
|cos| ~ 0.999). The worry at high dim: the tangent projector P(z) must still
extract a clean rank-1 tangent from a D x D slot-covariance, and g must commit
to one orientation in a space where the "wrong" directions vastly outnumber the
single right one. This sweep trains ONLY the walk variant at increasing D with
everything else (steps, warmup, ramp, slots, seed) held fixed to wm_s1's values,
and reports the section-coherence metrics vs D.

Outputs -> logs/<ts>_section_highdim/.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import wm_s1
from wm_s1 import CircleEnv, train, evaluate
from runs import run_dir, save_json

DIMS = (3, 16, 64, 128)


def main() -> None:
    torch.manual_seed(wm_s1.SEED)
    np.random.seed(wm_s1.SEED)
    out_dir = run_dir("section_highdim")
    env = CircleEnv(seed=wm_s1.SEED)
    data = env.sample_trajectories(wm_s1.N_TRAJ, wm_s1.H_TRAIN, seed=wm_s1.SEED)

    results = {"config": {"steps": wm_s1.STEPS, "warmup": wm_s1.WARMUP,
                          "ramp": wm_s1.RAMP, "n_slots": wm_s1.N_SLOTS,
                          "h_train": wm_s1.H_TRAIN, "dims": list(DIMS)}}
    rows = []
    for D in DIMS:
        print("\n" + "=" * 64 + f"\nLATENT_DIM = {D}\n" + "=" * 64)
        wm_s1.LATENT_DIM = D                       # override before model build
        model, _ = train("walk", data)
        metrics, _, _ = evaluate(model, env)
        metrics["learned_beta"] = round(float(model.mem.beta), 3)
        results[f"D={D}"] = metrics
        rows.append((D, metrics))
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    save_json(results, out_dir / "results.json")

    # section coherence vs latent dim
    dims = [d for d, _ in rows]
    orient = [m["section_orientation_consistency"] for _, m in rows]
    abscos = [m["section_median_abs_cos"] for _, m in rows]
    roll30 = [m["rollout_obs_rel_by_horizon"].get("30", np.nan) for _, m in rows]
    winding = [abs(m["winding_number"]) for _, m in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(dims, orient, "o-", label="orientation consistency")
    ax1.plot(dims, abscos, "s-", label="median |cos(e, tangent)|")
    ax1.plot(dims, winding, "^-", label="|winding number|")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(dims); ax1.set_xticklabels(dims)
    ax1.set_xlabel("latent dim"); ax1.set_ylabel("value")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Section coherence vs latent dim")
    ax1.axhline(1.0, color="gray", ls=":", alpha=0.6)
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(dims, roll30, "o-", color="crimson")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(dims); ax2.set_xticklabels(dims)
    ax2.set_xlabel("latent dim"); ax2.set_ylabel("relative obs error @ horizon 30")
    ax2.set_title("Open-loop rollout @30 vs latent dim")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "section_coherence_vs_dim.png", dpi=150)
    print(f"Saved {out_dir / 'section_coherence_vs_dim.png'}")
    plt.close(fig)

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    print(f"  {'dim':>5} | {'orient':>7} {'|cos|':>7} {'winding':>8} "
          f"{'roll@30':>8} {'beta':>7}")
    for D, m in rows:
        print(f"  {D:>5} | {m['section_orientation_consistency']:>7} "
              f"{m['section_median_abs_cos']:>7} {m['winding_number']:>8} "
              f"{m['rollout_obs_rel_by_horizon'].get('30', float('nan')):>8} "
              f"{m['learned_beta']:>7}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
