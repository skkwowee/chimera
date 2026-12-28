"""Equal round vs equal trigger training and scoring. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldrepeatwin16 import OUT, evaluate, fit, main


def compare(rows, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number, weight):
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    log = np.c_[state, np.log(number[0]), np.log(number[1])]
    last = np.c_[state, number[0] == 1, number[1] == 1]
    models = dict(
        base=pred["state_both"],
        last=mix(flags, p, target, base=last),
        direct=fit(log, win, fold, series, sample_weight=weight),
        log=mix(flags, p, target, base=log),
    )
    for label, w in dict(trigger=np.ones(len(win)), round=weight).items():
        totals = np.bincount(ids, weights=w)
        for name, ref in [("last", "base"), ("log", "last"), ("log", "direct")]:
            err = (models[name] - win) ** 2
            other = (models[ref] - win) ** 2
            diff = err - other
            sums = np.bincount(ids, weights=w * diff)
            low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    score=label,
                    model=name,
                    ref=ref,
                    brier=np.average(err, weights=w),
                    ref_brier=np.average(other, weights=w),
                    delta=np.average(diff, weights=w),
                    low=low,
                    high=high,
                )
            )


if __name__ == "__main__":
    rows = []
    main(extension=partial(evaluate, round_audit=partial(compare, rows)), with_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldroundweight16_scores.csv", index=False, float_format="%.10f")
