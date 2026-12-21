"""Extra development transfer. Exclude both test team names from scored
training. Maps and events may overlap. Series bootstrap at fixed scores.
Lead refers to first pair damage, not discharge. No validation or confirmation.
"""

import numpy as np
import pandas as pd
from gaplanes16 import OUT, LogisticRegression, StandardScaler, calls, development, inputs, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    keys = ["series", "demo", "round"]
    gap = d.sort_values(keys + ["seconds"]).groupby(keys).seconds.diff().dropna()
    assert gap.min() >= 5
    r, models, masks = inputs(d, h)
    test = r < n
    assert test.sum() == 201238
    # Label only after feature construction. Reconstruct each pair in the
    # same canonical T-then-CT order for direction-independent first damage.
    live = h[:, -1, :, 5] > 0
    rows, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    np.testing.assert_array_equal(r, rows)
    j += 5
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where(times > 0, times, 999).min(1)
    y = tick <= 192
    rd = d.groupby(keys).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r]
    test = ~test
    assert np.unique(rd[test]).size == 1037
    series = d.series.to_numpy()[r]
    assert not set(series[test]) & set(series[~test])
    teams = {s: set(f.pair.str.split("|", regex=False).explode()) for s, f in d.groupby("series")}
    assert all(len(t) == 2 for t in teams.values())
    groups = {}
    for s in np.unique(series[test]):
        allow = tuple(q for q in np.unique(series[~test]) if teams[q].isdisjoint(teams[s]))
        assert allow
        groups.setdefault(allow, []).append(s)
    pred = {k: np.full(len(r), np.nan) for k in models}
    for allow, held in groups.items():
        train = np.isin(series, allow)
        check = np.isin(series, held)
        assert not train[test].any() and not check[~test].any()
        for key, x in models.items():
            sc = StandardScaler()
            fit = LogisticRegression(C=0.1, max_iter=200, tol=1e-5).fit(sc.fit_transform(x[train]), y[train])
            assert fit.n_iter_.max() < 200 and np.isnan(pred[key][check]).all()
            pred[key][check] = fit.predict_proba(sc.transform(x[check]))[:, 1]
    assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
    ids = np.unique(series[test])
    g = np.searchsorted(ids, series)
    size = len(ids)
    w = np.random.default_rng(16).multinomial(size, np.ones(size) / size, size=5000)

    def bounds(ix, v):
        totals = w @ np.bincount(g[ix], weights=v, minlength=size)
        mass = w @ np.bincount(g[ix], minlength=size)
        if not mass.any():
            return np.nan, np.nan
        return np.quantile(totals[mass > 0] / mass[mass > 0], [0.025, 0.975])

    rows = []
    for name in ["all", "blocked", "quiet", "quiet_forward"]:
        m = test & masks[name]
        for model, p in pred.items():
            err = (p[m] - y[m]) ** 2
            for ref in ["base", "reverse"] if model == "forward" else ["base"]:
                diff = (pred[ref][m] - y[m]) ** 2 - err
                lo, hi = bounds(m, diff)
                a = calls(rd, time, p, m, 0.5)
                hits = a[y[a]]
                lower, upper = bounds(a, y[a])
                rows.append(
                    dict(
                        scope=name,
                        model=model,
                        ref=ref,
                        series=size,
                        fits=len(groups),
                        min_train=min(map(len, groups)),
                        pairs=m.sum(),
                        events=y[m].sum(),
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=lo,
                        high=hi,
                        positive=(np.bincount(g[m], weights=diff) > 0).sum(),
                        rounds=1037,
                        eligible=np.unique(rd[m]).size,
                        calls=len(a),
                        call_series=np.unique(series[a]).size,
                        hits=len(hits),
                        precision=y[a].mean() if len(a) else np.nan,
                        precision_low=lower,
                        precision_high=upper,
                        score=p[a].mean() if len(a) else np.nan,
                        lead_s=np.median(tick[hits]) / 64 if len(hits) else np.nan,
                        one_second=(tick[hits] >= 64).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplanetransfer.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
