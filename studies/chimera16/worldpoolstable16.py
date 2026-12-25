"""Series influence, read selection and winner calibration. Development only."""

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit, logit
from worldbroad16 import OUT, core
from worldpoolclock16 import main as run


def main():
    rows = []
    bins = []
    clock = core()["tick"]

    def audit(split, meta, g, eligible, delta, y, predictions):
        a = np.flatnonzero(eligible)
        ticks = clock + delta
        ordered = a[np.argsort(ticks[a], kind="stable")]

        def choose(seq):
            _, first = np.unique(g[seq], return_index=True)
            return seq[first]

        for scope, idx in [("all", a), ("first", choose(ordered)), ("last", choose(ordered[::-1]))]:
            rounds, inv, counts = np.unique(g[idx], return_inverse=True, return_counts=True)
            _, series = np.unique(meta.series.to_numpy()[rounds], return_inverse=True)
            sizes = np.bincount(series)
            n = len(rounds)
            m = len(sizes)
            w = 1 / counts[inv]
            actual = y[idx].astype(float)
            assert np.isin(actual, [0, 1]).all()
            assert np.isclose(w.sum(), n)
            sampling = np.random.default_rng(1631).multinomial(m, np.full(m, 1 / m), size=20000)
            for model in ["plusHPPath", "site", "damagePath", "plusHPDirect", "plusHPFixed"]:
                prob = predictions[model][idx].clip(1e-9, 1 - 1e-9)
                ref = predictions["plusHPPath"][idx].clip(1e-9, 1 - 1e-9)
                loss = (prob - actual) ** 2
                gap = (ref - actual) ** 2 - loss
                totals = np.bincount(series[inv], weights=w * gap)
                drop = (totals.sum() - totals) / (n - sizes)
                low, high = np.quantile((sampling @ totals) / (sampling @ sizes), [0.025, 0.975])
                # Remove the three largest series contributions favoring PlusHP.
                best = np.argsort(totals)[:3]
                trim = (totals.sum() - totals[best].sum()) / (n - sizes[best].sum())
                x = np.c_[np.ones(len(idx)), logit(prob)]
                sol = root(lambda b, x=x, w=w, actual=actual: x.T @ (w * (expit(x @ b) - actual)), [0.0, 1.0])
                assert sol.success
                err = 0.0
                for i in range(10):
                    use = (prob * 10).astype(int) == i
                    if not use.any():
                        continue
                    mass = w[use].sum()
                    avg = np.average(prob[use], weights=w[use])
                    freq = np.average(actual[use], weights=w[use])
                    err += abs(avg - freq) * mass / n
                    bins.append(
                        dict(split=split, scope=scope, model=model, bin=i, mass=mass, predicted=avg, actual=freq)
                    )
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        reads=len(idx),
                        rounds=n,
                        series=m,
                        brier=w @ loss / n,
                        logloss=-w @ (actual * np.log(prob) + (1 - actual) * np.log1p(-prob)) / n,
                        bias=w @ (prob - actual) / n,
                        ece=err,
                        intercept=sol.x[0],
                        slope=sol.x[1],
                        plus_minus_model=totals.sum() / n,
                        low=low,
                        high=high,
                        drop_min=drop.min(),
                        drop_max=drop.max(),
                        trim_three=trim,
                        series_mean=np.mean(totals / sizes),
                        series_better=(totals < 0).sum(),
                    )
                )

    run(audit, "worldpoolstable16")
    for data, key in [(rows, "audit"), (bins, "bins")]:
        pd.DataFrame(data).to_csv(OUT / f"worldpoolstable16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
