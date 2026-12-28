"""Shrink manpower cells and separate last-survivor effects. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldrepeatwin16 import OUT, evaluate, fit, main


def compare(rows, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number):
    r, k = number
    assert ((r >= 1) & (r <= 4) & (k >= 1) & (k <= 5)).all()
    np.testing.assert_array_equal(r, state[:, 3])
    np.testing.assert_array_equal(k, state[:, 8])
    side = state[:, 1]
    last = np.c_[r == 1, k == 1]
    cell = np.eye(20)[(r - 1) * 5 + k - 1]
    sidecell = cell * (2 * side[:, None] - 1)
    # Same slope penalty for each column. Smaller scales shrink the extra effects more.
    singles = np.c_[np.eye(4)[r - 1], np.eye(5)[k - 1]]
    mean = np.c_[state[:, 4:8] / r[:, None], state[:, 9:13] / k[:, None]]
    bank = dict(
        responder=last[:, 0],
        killer=last[:, 1],
        last=last,
        side=np.c_[last, last * side[:, None]],
        cells=np.c_[last, cell],
        shrink=np.c_[last, 0.25 * cell],
        by_side=np.c_[last, 0.25 * cell, 0.25 * sidecell],
        additive=singles,
        log_counts=np.c_[np.log(r), np.log(k)],
        average=np.c_[last, mean],
        health=np.c_[last, mean[:, [0, 4]]],
        gear=np.c_[last, mean[:, [1, 2, 5, 6]]],
        clock=np.c_[last, state[:, 2] * (2 * side - 1)],
        combined=np.c_[last, mean, state[:, 2] * (2 * side - 1)],
        average_cells=np.c_[last, mean, 0.25 * cell],
    )
    forecasts = {"baseline": pred["state_both"], "baseline_direct": pred["state"]}
    for name, features in bank.items():
        base = np.c_[state, features]
        forecasts[name] = mix(flags, p, target, base=base)
        forecasts[name + "_direct"] = fit(base, win, fold, series)
    groups = dict(
        all=r > 0,
        lone_responder=(r == 1) & (k > 1),
        lone_killer=(k == 1) & (r > 1),
        duel=(r == 1) & (k == 1),
        multiple=(r > 1) & (k > 1),
    )
    for group, m in groups.items():
        idx = np.unique(series[m], return_inverse=True)[1]
        counts = np.bincount(idx)
        samples = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
        for name in bank:
            v = forecasts[name]
            err = (v - win) ** 2
            for ref in ["baseline", "last", name + "_direct"]:
                diff = (err - (forecasts[ref] - win) ** 2)[m]
                totals = np.bincount(idx, weights=diff)
                lo, hi = np.quantile(totals[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        model=name,
                        ref=ref,
                        n=m.sum(),
                        series=len(counts),
                        wins=win[m].sum(),
                        expected=v[m].sum(),
                        brier=err[m].mean(),
                        ref_brier=((forecasts[ref][m] - win[m]) ** 2).mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        logloss=-np.log(np.where(win[m], v[m], 1 - v[m])).mean(),
                    )
                )


if __name__ == "__main__":
    rows = []
    main(extension=partial(evaluate, audit=partial(compare, rows)), with_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldmanpower16_scores.csv", index=False, float_format="%.10f")
