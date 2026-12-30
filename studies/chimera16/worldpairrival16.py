"""Competition among first-hit forecasts. Fixed picks and offline reranking."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import logit
from worldpaircal16 import OUT, assess, compare, evaluate, fit, main, test


def extract(p, pick, rounds):
    late = p[:, 10:20]
    top = late[pick].max(1)
    second = np.partition(late[pick], -2, axis=1)[:, -2]
    other = late.max(1)
    other[pick] = 0
    alt = np.zeros(len(pick))
    np.maximum.at(alt, np.unique(rounds, return_inverse=True)[1], other)
    assert (top >= alt).all()
    early = p[pick, :10]
    same = early[np.arange(len(pick)), late[pick].argmax(1)]
    return np.c_[second / top, alt / top, same, early.sum(1) - same]


def study(d, ids, sample, predict):
    series = d.series.to_numpy()
    rows = []

    def forecast(use, fold):
        q, right, aux = predict(use, fold)
        design = np.zeros((len(d), 6))
        design[use] = np.c_[np.ones(use.sum()), logit(q[use].clip(1e-7, 1 - 1e-7)), aux]
        return design, right

    count = np.bincount(ids)
    for split, rf in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer, right = forecast(np.ones(len(d), bool), rf)
        models = dict(logistic=[0, 1], rivals=[0, 1, 2, 3], early=[0, 1, 4, 5], both=list(range(6)))
        scores = {name: np.zeros(len(d)) for name in [*models, "constant"]}
        for f in np.unique(rf):
            held = rf == f
            train = ~np.isin(series, series[held])
            inner, actual = forecast(train, ids % 3)
            inner[held] = outer[held]
            for name, cols in models.items():
                p = fit(inner[:, cols], actual, rf, series, masks=[(train, held)])
                scores[name][held] = p[held]
            scores["constant"][held] = actual[train].mean()
            print(split, f, flush=True)
        for volume in (0.1, 0.2, 0.3, 1.0):

            def select(score, volume=volume, rf=rf):
                mask = np.zeros(len(rf), bool)
                for f in np.unique(rf):
                    pool = np.flatnonzero(rf == f)
                    mask[pool[np.argsort(-score[pool], kind="stable")[: round(volume * len(pool))]]] = True
                return mask

            fixed = select(outer[:, 1])
            assert np.array_equal(fixed, select(scores["logistic"]))
            for name, q in scores.items():
                chosen = select(q) if name != "constant" else fixed
                assert chosen.sum() == fixed.sum()
                change = (chosen & right).astype(float) - (fixed & right)
                sums = np.bincount(ids, weights=change)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                err = (q - right) ** 2
                delta = err - (scores["logistic"] - right) ** 2
                mass = np.bincount(ids, weights=fixed)
                diff = np.bincount(ids, weights=delta * fixed)
                low, high = np.quantile(diff[sample].sum(1) / mass[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        volume=volume,
                        model=name,
                        calls=chosen.sum(),
                        fixed_hits=right[fixed].sum(),
                        fixed_expected=q[fixed].sum(),
                        fixed_brier=err[fixed].mean(),
                        delta=delta[fixed].mean(),
                        low=low,
                        high=high,
                        changed=(chosen & ~fixed).sum(),
                        hits=right[chosen].sum(),
                        false=(~right[chosen]).sum(),
                        expected=q[chosen].sum(),
                        gain=change.mean(),
                        gain_low=lo,
                        gain_high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldpairrival16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    extension = partial(assess, extra=extract, study=study)
    return compare(
        d,
        now,
        *args,
        extension=partial(evaluate, now=now, with_time=True, extension=partial(test, extension=extension)),
        all_pairs=True,
    )


if __name__ == "__main__":
    main(extension=run)
