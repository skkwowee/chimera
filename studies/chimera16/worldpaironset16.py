"""Anticipate first pair damage at nested round alert budgets. Development only."""

import numpy as np
import pandas as pd
from worldrelaywin16 import deaths
from worldroundalert16 import OUT, collect, first, forecast, main, run


def compare(*args):
    data = run(*args, offset=8, audit=collect)
    d, u, v, _, _, truth, *_ = data
    time = data[-1] - 8
    n = len(d)
    assert n == 820 and (time > 0).all()
    ix = np.arange(n)
    stamp = d.forecast_tick.to_numpy()
    delay = stamp - d.trigger_tick.to_numpy() - 8
    victim, source = deaths(d, delay + data[-1], delay)
    np.testing.assert_array_equal(victim, truth)
    live = np.zeros((n, 10), bool)
    live[u, v] = True
    ok = (victim < 10) & (source >= 0) & (source < 10) & (victim // 5 != source // 5) & live[ix, source.clip(0, 9)]
    k = np.where(ok, source, 10)
    target = np.where(ok, victim, 10)
    assert live[ix[ok], target[ok]].all()
    ids = np.unique(d.series, return_inverse=True)[1]
    rid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rounds, initial = np.unique(rid, return_index=True)
    count = np.bincount(ids[initial])
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    lead = np.full(n, -1)
    for i in ix[ok]:
        row = d.trigger_row.iloc[i]
        lo, hi = np.searchsorted(log[:, 0], [row, row + 1])
        _, tick, a, b, _, kind, hp = log[lo:hi].T
        pair = ((a == k[i]) & (b == target[i])) | ((b == k[i]) & (a == target[i]))
        hurt = pair & (kind == 0) & (hp > 0) & (tick <= stamp[i] + time[i])
        if hurt.any():
            lead[i] = tick[hurt].min() - stamp[i]
    assert (lead <= time).all()
    fresh = lead >= 16
    possible = len(np.unique(rid[fresh]))
    print("eligible, positive lead, quarter, possible", ok.sum(), (lead > 0).sum(), fresh.sum(), possible)

    def predict(mask, fold):
        def pred(y):
            return forecast((*data[:5], y, *data[6:]), ix, mask, fold)

        def both(flag):
            return pred(np.where(flag, k, 10)) + pred(np.where(flag, target, 10))

        return dict(raw=pred(truth), death=both(time >= 16), onset=both(fresh))

    rows = []
    series = d.series.to_numpy()
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        outer = predict(np.ones(n, bool), fold)
        calls = {}
        for f in np.unique(fold):
            test = fold == f
            train = ~np.isin(series, series[test])
            inner = predict(train, ids % 3)
            for name, p in inner.items():
                peaks = pd.Series(p[train].max(1)).groupby(rid[train]).max().to_numpy()
                for volume in (0.1, 0.2, 0.3):
                    threshold = np.quantile(peaks, 1 - volume)
                    take = first(outer[name][test].max(1), threshold, rid[test], stamp[test])
                    calls.setdefault((volume, name), np.zeros(n, bool))[ix[test][take]] = True
        refs = {}
        for (volume, name), call in calls.items():
            assert len(np.unique(rid[call])) == call.sum()
            who = outer[name].argmax(1)
            assert live[ix, who].all()
            good = call & ((who == k) | (who == target))
            early = good & fresh
            if name == "raw":
                refs[volume] = early
            diff = early.astype(float) - refs[volume]
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    volume=volume,
                    model=name,
                    rounds=len(rounds),
                    possible=possible,
                    calls=call.sum(),
                    correct=good.sum(),
                    false=(call & ~good).sum(),
                    death_quarter=(good & (time >= 16)).sum(),
                    before=(good & (lead > 0)).sum(),
                    quarter=early.sum(),
                    half=(good & (lead >= 32)).sum(),
                    delta=diff.sum() / len(rounds),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "worldpaironset16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare, with_state=True)
