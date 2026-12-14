"""Supervise per-player movement and health changes at one, two and five seconds."""

import numpy as np
import pandas as pd
from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16)
RECIPES = {
    "horizonPool": dict(kind="pool", exponent=1.0, frames=5, horizon_weight=0.35),
    "horizonStrong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1, horizon_weight=0.35),
    "horizonNow": dict(kind="joint", exponent=1.0, frames=1, horizon_weight=0.35),
    "horizonHeavy": dict(kind="pool", exponent=1.0, frames=5, horizon_weight=1.0),
}


def labels(d, h, rows):
    # Build the lookup only on the supplied subset. Never cross gaps or round boundaries.
    meta = d.iloc[rows][["series", "demo", "round", "seconds"]].copy()
    key = pd.MultiIndex.from_frame(meta)
    assert key.is_unique
    meta["seconds"] += 5
    successor = key.get_indexer(pd.MultiIndex.from_frame(meta))
    ok = successor >= 0
    src = rows[ok]
    dst = rows[successor[ok]]
    out = np.full((len(d), 10, 6), -1, dtype=np.int8)
    now = h[src, -1]
    np.testing.assert_array_equal(now[:, :, :6], h[dst, 6, :, :6])
    for j, seconds in enumerate([1, 2, 5]):
        later = h[dst, 6 + 2 * seconds]
        valid = now[:, :, 5] > 0
        moved = np.linalg.norm(later[:, :, :3] - now[:, :, :3], axis=-1) > 40 * seconds
        out[src, :, 2 * j] = np.where(valid & (later[:, :, 5] > 0), moved, -1)
        out[src, :, 2 * j + 1] = np.where(valid, later[:, :, 5] < now[:, :, 5], -1)
    return out


if __name__ == "__main__":
    main(RECIPES, "horizon", STAGES, activity_inputs, extra_labels=labels)
