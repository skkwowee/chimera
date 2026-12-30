"""One alert per eligible round, with causal threshold crossing. Development only."""

import numpy as np
import pandas as pd
from worldalertpolicy16 import OUT, collect, forecast, main, run


def first(q, threshold, rid, stamp):
    crossed = np.flatnonzero(q >= threshold)
    ordered = crossed[np.argsort(stamp[crossed], kind="stable")]
    _, idx = np.unique(rid[ordered], return_index=True)
    return ordered[idx]


def tune(q, right, time, rid, stamp, budget):
    limit = 0.8 * budget * len(np.unique(rid))
    best = None
    for threshold in np.arange(0.05, 1.06, 0.01):
        ix = first(q, threshold, rid, stamp)
        false = (~right[ix]).sum()
        if false > limit:
            continue
        key = ((right[ix] & (time[ix] >= 16)).sum(), right[ix].sum(), -false, threshold)
        if best is None or key > best:
            best = key
    return best[-1]


def compare(*args):
    data = run(*args, offset=8, audit=collect)
    d = data[0]
    truth = data[5]
    time = data[-1] - 8
    n = len(d)
    assert n == 820 and (time > 0).all()
    ix = np.arange(n)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    rid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rounds, initial = np.unique(rid, return_index=True)
    stamp = d.forecast_tick.to_numpy()
    assert len(np.unique(np.c_[rid, stamp], axis=0)) == n
    possible = np.unique(rid[(truth < 10) & (time >= 16)]).size
    count = np.bincount(ids[initial])
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    timely = (*data[:5], np.where(time >= 16, truth, 10), *data[6:])

    def predict(mask, fold):
        raw = forecast(data, ix, mask, fold)
        early = forecast(timely, ix, mask, fold)
        who = raw.argmax(1)
        return dict(raw=(raw.max(1), who), rerank=(early[ix, who], who), timely=(early.max(1), early.argmax(1)))

    rows = []
    thresholds = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer = predict(np.ones(n, bool), fold)
        assert (outer["raw"][0] >= 0.7).sum() == (190 if split == "series" else 193)
        decisions = {}
        for f in np.unique(fold):
            test = fold == f
            train = ~np.isin(series, series[test])
            inner = predict(train, ids % 3)
            for budget in (0.03, 0.06, 0.10):
                for name, (q, who) in inner.items():
                    threshold = tune(
                        q[train], who[train] == truth[train], time[train], rid[train], stamp[train], budget
                    )
                    thresholds.append(
                        dict(
                            split=split,
                            fold=f,
                            model=name,
                            budget=budget,
                            threshold=threshold,
                            train_rounds=len(np.unique(rid[train])),
                        )
                    )
                    pick = first(outer[name][0][test], threshold, rid[test], stamp[test])
                    decisions.setdefault((budget, name), np.zeros(n, bool))[ix[test][pick]] = True
        refs = {}
        for (budget, name), call in decisions.items():
            assert len(np.unique(rid[call])) == call.sum()
            q, who = outer[name]
            good = call & (who == truth)
            early = good & (time >= 16)
            if name == "raw":
                refs[budget] = early
            diff = early.astype(float) - refs[budget]
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    budget=budget,
                    model=name,
                    rounds=len(rounds),
                    possible=possible,
                    calls=call.sum(),
                    expected=q[call].sum(),
                    correct=good.sum(),
                    false=(call & ~good).sum(),
                    quarter=early.sum(),
                    half=(good & (time >= 32)).sum(),
                    missed=possible - early.sum(),
                    delta=diff.sum() / len(rounds),
                    low=lo,
                    high=hi,
                )
            )
    for suffix, items in [("scores", rows), ("thresholds", thresholds)]:
        pd.DataFrame(items).to_csv(OUT / f"worldroundalert16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare, with_state=True)
