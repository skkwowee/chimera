"""Nested calibration of the selected 500 ms replay pair. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from worldammotiming16 import OUT, compare, evaluate, joint, main, test
from worldpreaim16 import fit


def assess(d, rid, s, stable, x, g, dst, y, t, block, *, extra=None, study=None):
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    z = np.c_[x, block[g], stable[g]]
    target = np.where(y < 10, y + 10 * (t >= 32), 20)

    def predict(use, fold):
        shooters = use[rid]
        take = shooters[g]
        local = np.cumsum(shooters) - 1
        p = joint(
            z[take],
            local[g[take]],
            dst[take],
            target[shooters],
            series[rid[shooters]],
            fold[rid[shooters]],
            competing=True,
        )
        mass = p[:, 10:20]
        confidence = mass.max(1)
        rank = np.lexsort((s[shooters], -confidence, rid[shooters]))
        pick = rank[np.r_[True, np.diff(rid[shooters][rank]) != 0]]
        np.testing.assert_array_equal(rid[shooters][pick], np.flatnonzero(use))
        q = np.zeros(len(d))
        correct = np.zeros(len(d), bool)
        q[use] = confidence[pick]
        correct[use] = (mass.argmax(1)[pick] + 10) == target[shooters][pick]
        if extra is not None:
            return q, correct, extra(p, pick, rid[shooters])
        return q, correct

    if study is not None:
        return study(d, ids, sample, predict)
    rows = []
    for split, rf in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        q, right = predict(np.ones(len(d), bool), rf)
        calibrated = np.zeros(len(d))
        shifted = np.zeros(len(d))
        mean = np.zeros(len(d))
        for f in np.unique(rf):
            held = rf == f
            train = ~np.isin(series, series[held])
            inner, actual = predict(train, ids % 3)
            scores = np.where(held, q, inner).clip(1e-7, 1 - 1e-7)
            design = np.c_[np.ones(len(d)), logit(scores)]
            # Fit only to out-of-fold top pairs from the outer training series.
            _, coef = fit(design, actual, rf, series, masks=[(train, held)], coefficients=True)
            b = coef[held][0]
            assert b[1] > 0
            calibrated[held] = expit(design[held] @ b)
            rate = actual[train].mean()
            mean[held] = rate
            lo, hi = -30.0, 30.0
            for _ in range(60):
                shift = (lo + hi) / 2
                if expit(design[train, 1] + shift).mean() > rate:
                    hi = shift
                else:
                    lo = shift
            shifted[held] = expit(design[held, 1] + shift)
            print(split, f, train.sum(), actual.sum(), b, flush=True)
        for volume in (0.1, 0.2, 0.3, 1.0):
            call = []
            for f in np.unique(rf):
                pool = np.flatnonzero(rf == f)
                call.extend(pool[np.argsort(-q[pool], kind="stable")[: round(volume * len(pool))]])
            call = np.asarray(call)
            idx = ids[call]
            denom = np.bincount(idx, minlength=ids.max() + 1)[sample].sum(1)
            assert denom.min() > 0

            def ci(value, idx=idx, denom=denom):
                sums = np.bincount(idx, weights=value, minlength=ids.max() + 1)
                return np.quantile(sums[sample].sum(1) / denom, [0.025, 0.975])

            for name, p in dict(raw=q, shift=shifted, logistic=calibrated, constant=mean).items():
                gap = p[call] - right[call]
                loss = gap**2
                diff = loss - (q[call] - right[call]) ** 2
                low, high = ci(diff)
                gl, gh = ci(gap)
                rows.append(
                    dict(
                        split=split,
                        volume=volume,
                        model=name,
                        calls=len(call),
                        observed=right[call].sum(),
                        expected=p[call].sum(),
                        gap=gap.mean(),
                        gap_low=gl,
                        gap_high=gh,
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldpaircal16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(
        d,
        now,
        *args,
        extension=partial(evaluate, now=now, with_time=True, extension=partial(test, extension=assess)),
        all_pairs=True,
    )


if __name__ == "__main__":
    main(extension=run)
