"""Evaluate within-demo ordering and probability calibration on development folds."""

import sys

import numpy as np
import pandas as pd
from checkshareloss15 import run
from integrate15 import offset
from roundrank15 import MODES, pairs
from swing15 import DEST, load_forecasts, partition


def main(test):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, _, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    windows = []
    stats = []
    for fold in range(8):
        tr, te = partition(frame, fold)
        assert te.max() < len(y)
        train = pairs(frame, h, labels, tr)
        held = pairs(frame, h, labels, te)
        assert not np.intersect1d(train, held).size
        for split, p in [("train", train), ("held", held)]:
            a, b = p.T
            assert (labels[a] == 2).all() and (labels[b] == 0).all()
            assert (frame.series.to_numpy()[a] == frame.series.to_numpy()[b]).all()
            assert (frame["round"].to_numpy()[a] != frame["round"].to_numpy()[b]).all()
            stats.append(dict(fold=fold, split=split, pairs=len(p), unique_windows=len(np.unique(p))))
        windows.append(held)
    a, b = np.concatenate(windows).T
    print(pd.DataFrame(stats).to_string(index=False))
    if test:
        return
    rows = []
    for kind in ("specialist", "blend"):
        results = {}
        for mode in MODES:
            p = np.load(DEST / f"roundrank-{mode}.npy").mean(0)
            if kind == "blend":
                p = offset(0.75 * m["candidate"]["direction"][:, 1].astype(float) + 0.25 * p, 0.15)
            wins = (p[a] > p[b]).astype(float) + 0.5 * (p[a] == p[b])
            results[mode] = pd.Series(wins).groupby(d.series.to_numpy()[a]).mean()
        for control in ("sign", "point", "random"):
            for mode in MODES:
                if mode == control:
                    continue
                delta = (results[mode] - results[control]).to_numpy()
                lo, hi = np.quantile(
                    np.random.default_rng(1515).choice(delta, (20000, len(delta))).mean(1), [0.025, 0.975]
                )
                rows.append(
                    dict(
                        kind=kind,
                        control=control,
                        recipe=mode,
                        pairs=len(a),
                        unique_windows=len(np.unique([a, b])),
                        series=len(delta),
                        accuracy=results[mode].mean(),
                        gain=delta.mean(),
                        lower=lo,
                        upper=hi,
                        improved=(delta > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.query("recipe=='matched'").round(6).to_string(index=False))
    pd.DataFrame(stats).to_csv(DEST / "roundrank_pairs.csv", index=False)
    table.to_csv(DEST / "roundrank_order.csv", index=False)


if __name__ == "__main__":
    test = "--test" in sys.argv
    if not test:
        run("roundrank", MODES)
    main(test)
