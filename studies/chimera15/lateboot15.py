"""Resample whole series and recompute matched false-positive operating points."""

import sys

import numpy as np
import pandas as pd
from latecurve15 import curve, data
from swing15 import DEST

LIMITS = (0.05, 0.08, 0.10)


def recalls(p, pos, negative, w, series, counts):
    # Collapse tied scores within each series before searching a pooled ROC curve.
    mask = pos | negative
    levels, idx = np.unique(-p[mask], return_inverse=True)

    def cumulative(which):
        mass = np.zeros((len(levels) + 1, 16))
        np.add.at(mass, (idx + 1, series[mask]), w[mask] * which[mask])
        return mass.cumsum(0)

    hits = cumulative(pos)
    fp = cumulative(negative)

    def total(table, index):
        return (table[index] * counts).sum(1)

    result = []
    for limit in LIMITS:
        goal = limit * total(fp, -1)
        lo = np.zeros(len(counts), int)
        hi = np.full(len(counts), len(levels))
        while (hi - lo > 1).any():
            mid = (lo + hi) // 2
            use = total(fp, mid) <= goal
            lo = np.where(use, mid, lo)
            hi = np.where(use, hi, mid)
        alpha = (goal - total(fp, lo)) / (total(fp, hi) - total(fp, lo))
        recall = ((1 - alpha) * total(hits, lo) + alpha * total(hits, hi)) / total(hits, -1)
        for i in range(3):
            wt = w[mask] * counts[i, series[mask]]
            expected = curve(pos[mask], p[mask], wt, limit)[0]
            np.testing.assert_allclose(recall[i], expected, atol=1e-9)
        result.append(recall)
    return np.stack(result)


def main(mode):
    assert mode in ("timing", "split", "pairs")
    d, changed, late, w, models = data(mode == "split", mode == "pairs")
    _, series = np.unique(d.series.to_numpy(), return_inverse=True)
    assert series.max() == 15
    counts = np.vstack([np.ones(16), np.random.default_rng(1515).multinomial(16, np.full(16, 1 / 16), size=5000)])
    rows = []
    for task, pos in [("late", late), ("all", changed)]:
        control = recalls(models["control"], pos, ~changed, w, series, counts)
        for key, p in models.items():
            if key == "control":
                continue
            values = recalls(p, pos, ~changed, w, series, counts)
            for limit, v, c in zip(LIMITS, values, control, strict=True):
                lo, hi = np.quantile(v[1:] - c[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        task=task,
                        recipe=key,
                        fpr=limit,
                        control=c[0],
                        recall=v[0],
                        gain=v[0] - c[0],
                        lower=lo,
                        upper=hi,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / f"lateboot_{mode}.csv", index=False)
    print(table.query("task=='late' and fpr==0.08").round(6).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "timing")
