"""Nested exposure forecasts for immediate trades and winner. Development spectator only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, cohort, fit


def trades(d, k, stop, u, i):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    who = np.full(len(d), -1)
    for n in np.flatnonzero(stop <= 64):
        r = d.trigger_row.iloc[n]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, _ = log[lo:hi].T
        t = d.trigger_tick.iloc[n] + stop[n]
        a = np.flatnonzero((kind == 1) & (tick == t))
        if len(a) == 1 and t < d.trigger_plant.iloc[n] and dst[a[0]] == k[n] and gun[a[0]] == 1:
            who[n] = src[a[0]]
    return who[u] == i


def aggregate(v, g, n):
    z = np.zeros((n, v.shape[1]))
    np.maximum.at(z, g, v)
    return z


def main(*, extension=None, output="worldopenvalue16"):
    d, x, k, age, stop, u, i, j, bank, first = cohort()
    assert len(u) == 23287 and (first <= 32).sum() == 597
    take, g = np.unique(u, return_inverse=True)
    n = len(take)
    series = d.series.to_numpy()[take]
    cluster = np.unique(series, return_inverse=True)[1]
    side = k[take] >= 5
    win = d.win.to_numpy()[take] == side
    np.testing.assert_array_equal(win[g], d.win.to_numpy()[u] == (i < 5))
    trade = trades(d, k, stop, u, i)
    live = x[:, :, 5] > 0
    context = [np.ones(n), side, age[take] / 6400, np.bincount(g)]
    for mask in (np.arange(10) // 5 != k[:, None] // 5, np.arange(10) // 5 == k[:, None] // 5):
        use = mask & live
        context.extend(
            [use.sum(1)[take]]
            + [(use * x[:, :, c]).sum(1)[take] / scale for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    state = np.column_stack(context)
    actor = np.c_[state[g], bank["motion"][:, 1:]]
    direct = np.c_[state, aggregate(bank["motion"][:, 1:], g, n)]
    results = []
    if extension is not None:
        outcomes, variants = extension
        labels = outcomes(d, k, stop, u, i, first, trade)
    for split, fold in [
        ("series", cluster % 5),
        ("maps", np.unique(d["map"].to_numpy()[take], return_inverse=True)[1]),
    ]:
        pred = {}

        def score(target, name, z, y, train, test, pred=pred):
            ids = g if target == "trade" else np.arange(n)
            testmask = test[ids]
            p = fit(z, y, None, series[ids], masks=[(train[ids], testmask)])
            a = pred.setdefault((target, name), np.full(len(y), np.nan))
            assert np.isnan(a[testmask]).all()
            a[testmask] = p[testmask]

        for f in np.unique(fold):
            test = fold == f
            train = ~np.isin(series, series[test])
            inner = cluster % 4
            masks = [(train[g], test[g])]
            for h in np.unique(inner[train]):
                masks.append(((train & (inner != h))[g], (train & (inner == h))[g]))
            score("trade", "direct", actor, trade, train, test)
            score("win", "direct", direct, win, train, test)

            def forecast(features, y, masks=masks, train=train, test=test):
                p = fit(features, y, None, series[g], masks=masks)
                assert np.isfinite(p[(train | test)[g]]).all()
                return np.nan_to_num(p)

            if extension is None:
                forecasts = {name: forecast(bank[name], first <= 32)[:, None] for name in ("motion", "corner", "peer")}
            else:
                forecasts = dict(variants({name: forecast(bank["motion"], y) for name, y in labels.items()}))
            for name, p in forecasts.items():
                score("trade", name, np.c_[actor, p], trade, train, test)
                sums = np.column_stack([np.bincount(g, weights=v) for v in p.T])
                score("win", name, np.c_[direct, aggregate(p, g, n), sums], win, train, test)
        for (target, name), p in pred.items():
            assert np.isfinite(p).all()
            y, group = (trade, cluster[g]) if target == "trade" else (win, cluster)
            err = (p - y) ** 2
            diff = err - (pred[target, "direct"] - y) ** 2
            counts = np.bincount(group)
            totals = np.bincount(group, weights=diff)
            sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
            lo, hi = np.quantile(totals[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
            for cutoff in [0.05, 0.1, 0.25] if target == "trade" else [0.5]:
                call = p >= cutoff
                results.append(
                    dict(
                        split=split,
                        target=target,
                        model=name,
                        n=len(y),
                        events=y.sum(),
                        expected=p.sum(),
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        cutoff=cutoff,
                        calls=call.sum(),
                        false=(call & ~y).sum(),
                        expected_calls=p[call].sum(),
                        half=(call & y & (stop[u] >= 32)).sum() if target == "trade" else -1,
                    )
                )
    pd.DataFrame(results).to_csv(OUT / f"{output}_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
