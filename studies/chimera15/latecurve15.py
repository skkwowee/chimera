"""Compare late-change detection at equal false-positive rates on development windows."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checktiming15 import LATE, MODES, SPLITS, load
from sixscene15 import change, update
from sklearn.metrics import auc, roc_curve
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def curve(y, p, w, limit):
    x, t, _ = roc_curve(y, p, sample_weight=w, drop_intermediate=False)
    keep = x < 0.1
    area = auc(np.r_[x[keep], 0.1], np.r_[t[keep], np.interp(0.1, x, t)]) / 0.1
    return np.interp(limit, x, t), area


def data(repeat, pairs=False):
    from features14 import development

    d, y, m = load_forecasts()
    df, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    states, idx = targets(df, h, r)
    linked = idx[: len(y)] >= 0
    early = (states[: len(y)][linked, :, 0] == 0).reshape(-1, 2, 5).sum(2)
    changed = y[linked] != 1
    late = changed & (early[:, 0] == early[:, 1])
    assert late.sum() == 1357
    w = weights(d[linked])
    base = construct(m["candidate"])["both"]
    first = load("timing", MODES, "equal")
    second = load("repeattiming", MODES, "repeatequal")
    if repeat:
        first.update(load("splittime", SPLITS, "equal"))
        second.update(load("repeatsplit", SPLITS, "repeatequal"))
    models = {
        k: change(update(base, np.concatenate([v, second[k]])[:, :, [0, 2]].sum(2)))[linked] for k, v in first.items()
    }
    if pairs:
        models = {
            k: change(update(base, v[:, :, [0, 2]].sum(2)))[linked] for k, v in load("latepair", LATE, "equal").items()
        }
    return d[linked], changed, late, w, models


def main(repeat, pairs=False):
    _, changed, late, w, models = data(repeat, pairs)
    limit = np.average(models["control"][~changed] > 0.5, weights=w[~changed])
    rows = []
    for name, p in models.items():
        for task, pos in [("all", changed), ("late", late)]:
            mask = pos | ~changed
            recall, area = curve(pos[mask], p[mask], w[mask], limit)
            rows.append(
                dict(
                    recipe=name,
                    task=task,
                    positive=pos.sum(),
                    negative=(~changed).sum(),
                    fixed_recall=np.average(p[pos] > 0.5, weights=w[pos]),
                    fixed_fpr=np.average(p[~changed] > 0.5, weights=w[~changed]),
                    target_fpr=limit,
                    matched_recall=recall,
                    mean_recall=area,
                )
            )
    table = pd.DataFrame(rows)
    file = "latepair_curve" if pairs else "splitcurve" if repeat else "latecurve"
    table.to_csv(DEST / f"{file}.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main("repeat" in sys.argv, "pairs" in sys.argv)
