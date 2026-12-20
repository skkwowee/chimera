"""Fit opening round models with train-only scaling. No incumbent forecasts
enter the fit. Hold the first aim signal or update at later quiet frames.
Evaluate first and ten-second cohorts separately, weighted equally per round.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapyaw16 import geometry
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    time = d.seconds.to_numpy()
    counts = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -1].any(1)
    quiet = (counts >= 2).all(1) & ~fire
    first = choose(rd, time, quiet)
    lookup = np.full(rd.max() + 1, -1)
    lookup[rd[first]] = first
    start = lookup[rd]
    age = time - time[start]
    r = np.flatnonzero((start >= 0) & (age >= 0) & (age <= 10))
    assert (first < n).sum() == 772 and (r < n).sum() == 2308
    q = r[quiet[r]]
    last = np.full(len(d), -1)
    for k in np.lexsort((time[r], rd[r])):
        row = r[k]
        if quiet[row]:
            latest = row
        last[row] = latest
    assert (rd[last[r]] == rd[r]).all() and (time[last[r]] <= time[r]).all()
    g = geometry(h[q])
    origin = np.searchsorted(q, start[r])
    fresh = np.searchsorted(q, last[r])
    np.testing.assert_array_equal(q[origin], start[r])
    np.testing.assert_array_equal(q[fresh], last[r])
    x = h[r, -1]
    live = x[:, :, 5] > 0
    totals = [(x[:, :, k] * live).reshape(-1, 2, 5).sum(2) for k in (5, 6, 7)]
    state = np.column_stack([time[r], x[:, 0, 13], counts[r], *totals, pd.get_dummies(d.iloc[r]["map"]).to_numpy()])
    bank = {k: g[k][origin] for k in ("actual", "lag1", "yaw_mean", "distance", "motion", "smoothed")}
    bank["refresh"] = g["actual"][fresh]
    return d, n, r, rd[r], age[r], state, bank


def main():
    d, n, r, rd, age, state, bank = design()
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("teams", "maps"):
        for scope in ("first", "ten"):
            include = age == 0 if scope == "first" else age >= 0
            use = include & (r < n)
            group = pd.factorize(d.series.iloc[r[use]])[0]
            w = 1 / np.bincount(rd[include])[rd]
            assert np.isfinite(w).all()
            m = group.max() + 1
            boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
            mass = boot @ np.bincount(group, w[use])
            for archive in ("expanded", "scored", "extra"):
                pred = {key: np.full(len(r), np.nan) for key in ["state", *bank]}
                for _, _, tr, te in folds(d, split == "maps"):
                    a, b = include & np.isin(r, tr), include & np.isin(r, te)
                    if archive == "scored":
                        a &= r < n
                    if archive == "extra":
                        a &= r >= n
                    if not b.any():
                        continue
                    assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
                    for key, p in pred.items():
                        x = state if key == "state" else np.c_[state, bank[key]]
                        sc = StandardScaler().fit(x[a], sample_weight=w[a])
                        model = LogisticRegression(C=0.03, max_iter=500).fit(
                            sc.transform(x[a]), y[a], sample_weight=w[a]
                        )
                        assert model.n_iter_.max() < 500 and np.isnan(p[b]).all()
                        p[b] = model.predict_proba(sc.transform(x[b]))[:, 1]
                for key, p in pred.items():
                    assert np.isfinite(p[use]).all()
                    err = (p[use] - y[use]) ** 2
                    for ref in ("state", "yaw_mean"):
                        diff = (pred[ref][use] - y[use]) ** 2 - err
                        draws = boot @ np.bincount(group, diff * w[use]) / mass
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                archive=archive,
                                model=key,
                                ref=ref,
                                n=use.sum(),
                                rounds=len(np.unique(rd[use])),
                                brier=np.average(err, weights=w[use]),
                                gain=np.average(diff, weights=w[use]),
                                low=np.quantile(draws, 0.025),
                                high=np.quantile(draws, 0.975),
                            )
                        )
                np.savez(
                    OUT / f"gaprefit-{split}-{scope}-{archive}-local.npz",
                    r=r[use],
                    **{k: p[use] for k, p in pred.items()},
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaprefit.csv", index=False)
    print(
        df.query("ref=='state' and model in ['state','actual','lag1','refresh'] and archive=='expanded'")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
