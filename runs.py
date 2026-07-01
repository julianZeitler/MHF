"""Per-run output directories: ``logs/<timestamp>_<experiment>/``.

Same naming convention as the latent-structure repo: every run writes to a fresh
timestamped, experiment-named directory so earlier runs are never overwritten.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

LOGS_DIR = Path(__file__).parent / "logs"


def run_dir(experiment: str) -> Path:
    """Create and return ``logs/<timestamp>_<experiment>/`` for the current run."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    d = LOGS_DIR / f"{stamp}_{experiment}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def trajectory_stats(items: list) -> dict:
    """Summarize named retrieval trajectories as start / converged / steps.

    ``items`` is a list of ``(name, traj)`` where ``traj`` is a ``(T, d)`` tensor.
    """
    return {
        name: {
            "start": traj[0].tolist(),
            "converged": traj[-1].tolist(),
            "steps": len(traj) - 1,
        }
        for name, traj in items
    }


def save_json(obj: dict, path: Path) -> None:
    """Dump ``obj`` to ``path`` as JSON (tensors/arrays coerced to plain lists)."""
    import numpy as np
    import torch

    def default(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, (np.ndarray, np.generic)):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"not JSON-serializable: {type(o)}")

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)
    print(f"Saved {path}")
