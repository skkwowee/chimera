"""Score directed damage forecasts and controls preserving expected counts."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import OUT, development, load_forecasts
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def independent(p, mask):
    # Reallocate expected counts independently within each direction.
    a = p * mask
    sender = a.sum(2, keepdims=True)
    receiver = a.sum(1, keepdims=True)
    total = (receiver * mask).sum(2, keepdims=True)
    q = sender * receiver * mask / np.where(total > 0, total, 1)
    for axis in (1, 2):
        np.testing.assert_allclose(a.sum(axis), q.sum(axis), atol=1e-9)
    assert q.max() <= 1
    return q


def rank(p, y):
    # Equal weight per eligible visit, compare targets for the same sender.
    pairs = (y[:, :, :, None] == 1) & (y[:, :, None, :] == 0)
    delta = p[:, :, :, None] - p[:, :, None, :]
    count = pairs.sum((1, 2, 3))
    hits = (pairs * ((delta > 0) + 0.5 * (delta == 0))).sum((1, 2, 3))
    return hits / count.clip(min=1), count > 0


def main():
    profile = "spatial" if "--spatial" in sys.argv else "edge"
    if "--chronology" in sys.argv:
        profile = "chronology"
    if "--recent" in sys.argv:
        profile = "recent"
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    nxt, truth = outcomes(d, h)
    n = len(dev)
    y = truth[:n]
    mask = y >= 0
    count = mask.sum((1, 2))
    use = count > 0
    assert (nxt[:n][use] >= 0).all()
    peer = peer_index(h[:n, -1, :, 5] > 0)
    w = weights(dev[use])

    def mean(a):
        return (a * mask).sum((1, 2))[use] / count[use]

    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        p = bank["person"].mean(0, dtype=float)
        loss = mean((p - y) ** 2)
        hit, eligible = rank(p, y)
        wr = weights(dev[eligible])
        for control, q in dict(
            refit=bank["peer"].mean(0, dtype=float),
            additive=bank["event"].mean(0, dtype=float),
            frozen=np.take_along_axis(p, peer[:, None, :], axis=2),
            uniform=(p * mask).sum(2, keepdims=True) / mask.sum(2, keepdims=True).clip(min=1) * mask,
            independent=independent(p, mask),
        ).items():
            if profile == "recent":
                control = {"refit": "rotated_hits", "additive": "current"}.get(control, control)
            if profile == "chronology":
                control = {"refit": "mean_past", "additive": "current"}.get(control, control)
            prior = mean((q - y) ** 2)
            ref, _ = rank(q, y)
            rows.append(
                dict(
                    split=split,
                    control="no_geometry" if profile == "spatial" and control == "additive" else control,
                    windows=use.sum(),
                    edges=count.sum(),
                    observed=w @ mean(y),
                    predicted=w @ mean(p),
                    brier=w @ loss,
                    reference=w @ prior,
                    rank_windows=eligible.sum(),
                    accuracy=wr @ hit[eligible],
                    ref_accuracy=wr @ ref[eligible],
                    **interval(dev[use], w, prior - loss),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}events.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
