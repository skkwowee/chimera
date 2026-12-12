"""Development candidate for future evaluation. NumPy-only. See protocol.md."""

from pathlib import Path

import numpy as np
from portable import MAPS, forecast, prepare

ROOT = Path(__file__).resolve().parent


def compare(history, side, seconds, map_name, folder=ROOT):
    """Return the replicated neural probability and experimental equal blend."""
    x, valid, ctx = prepare(history, side, seconds)
    names = np.broadcast_to(map_name, (len(x),))
    clocks = (np.broadcast_to(seconds, (len(x),))[:, None] == np.arange(4, 31, 2)).astype(np.float32)
    avg = np.sum(x * valid[..., None], axis=1) / valid.sum(axis=1, keepdims=True).astype(np.float32)
    low = np.where(valid[..., None], x, np.inf).min(axis=1)
    high = np.where(valid[..., None], x, -np.inf).max(axis=1)
    data = np.column_stack([ctx[:, :2], clocks, clocks * ctx[:, :1], avg, high, low])
    with np.load(Path(folder) / "ridge.npz", allow_pickle=False) as w:
        z = np.clip((data - w["center"]) / w["scale"], -8, 8)
        design = np.column_stack([np.ones(len(x)), z])
        coef = w["beta"].reshape(1 + len(MAPS), -1)
        logit = design @ coef[0]
        for i, name in enumerate(MAPS):
            use = names == name
            logit[use] += design[use] @ coef[i + 1]
    linear = 1 / (1 + np.exp(-np.clip(logit, -80, 80)))
    neural = forecast(history, side, seconds, map_name, Path(folder) / "motion_weights.npz")
    return neural, (neural + linear) / 2
