"""First eligible forecast adjustments within all-trigger models. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from worldrepeatwin16 import OUT, evaluate, fit, main


def calibration(y, v):
    l = logit(v)
    intercept = brentq(lambda b: expit(l + b).mean() - y.mean(), -40, 40)
    x = np.c_[np.ones(len(v)), l]
    beta = np.array([intercept, 1.0])
    for _ in range(20):
        p = expit(x @ beta)
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x), x.T @ (p - y))
        beta -= step
        if abs(step).max() < 1e-8:
            break
    assert abs(step).max() < 1e-7
    return intercept, beta[1]


def compare(rows, first, low, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number):
    r, k = number
    side = state[:, 1]
    sign = 2 * side - 1
    log = np.c_[state, np.log(r), np.log(k)]
    mean = np.c_[state[:, 4:7] / r[:, None], state[:, 9:12] / k[:, None]]
    delta = mean[:, :3] - mean[:, 3:]
    initial = np.c_[first, first * sign]
    resources = np.c_[delta, delta * sign[:, None]]
    early = first[:, None] * resources
    bank = dict(
        base=log,
        flag=np.c_[log, first],
        side=np.c_[log, initial],
        mean=np.c_[log, resources],
        partial=np.c_[log, initial, 0.25 * early],
        full=np.c_[log, initial, early],
        shared=np.c_[log, initial, resources, 0.25 * early],
        low=np.c_[log, low],
        low_side=np.c_[log, initial, low, low * sign[:, None]],
    )
    report(rows, first, side, split, fold, series, p, flags, target, mix, win, bank, {})


def report(rows, first, side, split, fold, series, p, flags, target, mix, win, bank, refs):
    mixed = {name: mix(flags, p, target, base=x) for name, x in bank.items()}
    direct = {name: fit(x, win, fold, series) for name, x in bank.items()}
    for group, m in dict(
        all=np.ones(len(win), bool),
        first=first,
        first_T=first & (side == 1),
        first_CT=first & (side == 0),
        later=~first,
    ).items():
        ids = np.unique(series[m], return_inverse=True)[1]
        counts = np.bincount(ids)
        sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
        y = win[m]
        for name, v in mixed.items():
            intercept, slope = calibration(y, v[m])
            err = (v[m] - y) ** 2
            comparisons = dict(base=mixed["base"], direct=direct[name])
            if name in refs:
                comparisons[refs[name]] = mixed[refs[name]]
            for ref, other in comparisons.items():
                diff = err - (other[m] - y) ** 2
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        model=name,
                        ref=ref,
                        n=m.sum(),
                        rate=y.mean(),
                        forecast=v[m].mean(),
                        intercept=intercept,
                        slope=slope,
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )


def run(frame, k, stop, g, a, truth, models, now, age):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    assert first.sum() == 1778
    live = now[:, :, 5] > 0
    enemy = np.arange(10) // 5 != k[:, None] // 5
    light = now[:, :, 7] < 2000
    low = np.column_stack([((live & mask) & light).sum(1) / (live & mask).sum(1) for mask in (enemy, ~enemy)])
    rows = []
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, low))
    pd.DataFrame(rows).to_csv(OUT / "worldfirstcal16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
