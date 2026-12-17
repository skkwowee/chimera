"""Test within-team assignment against sharing probabilities among active teammates."""

import sys

import numpy as np
import pandas as pd
from anticipate16 import outcomes
from checkanticipate16 import NAMES
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main(profile):
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    nxt, target = outcomes(d, h)
    use = nxt[: len(dev)] >= 0
    f = dev[use]
    w = weights(f)
    y = target[: len(dev)][use].reshape(-1, 2, 5, 6)
    live = y[..., :1] >= 0
    n = live.sum(2, keepdims=True)
    assert (n > 0).all()
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        p = bank["person"].mean(0, dtype=float)[use].reshape(y.shape)
        pooled = (p * live).sum(2, keepdims=True) / n
        np.testing.assert_allclose((live * (p - pooled)).sum(2), 0, atol=1e-12)

        def losses(pred, live=live):
            return (((pred - y) ** 2) * live).sum((1, 2)) / live.sum((1, 2))

        baseline = losses(pooled)
        full = losses(p)
        positive = (y[:, :, :, None] == 1) & (y[:, :, None, :] == 0)
        gap = p[:, :, :, None] - p[:, :, None, :]
        wins = ((gap > 0) + 0.5 * (gap == 0)) * positive
        for k, name in enumerate(NAMES):
            denom = w @ positive[..., k].sum((1, 2, 3))
            rows.append(
                dict(
                    split=split,
                    event=name,
                    pair_accuracy=(w @ wins[..., k].sum((1, 2, 3))) / denom,
                    reference=w @ baseline[:, k],
                    brier=w @ full[:, k],
                    **interval(f, w, baseline[:, k] - full[:, k]),
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(OUT / f"{profile}ownership.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main("conditional" if "--conditional" in sys.argv else "anticipate")
