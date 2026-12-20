"""Replace lagged horizontal angles with ones from nearby players on the
same map and side. Outer training donors only, always from another series.
Team exclusions only. Held-map folds have no suitable donors by definition.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaprefit16 import design
from history16 import OUT, development, folds
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    state = state[age == 0]
    r = r[age == 0]
    f = d.iloc[r]
    series = f.series.to_numpy()
    maps = f["map"].to_numpy()
    y = f.win.to_numpy()
    h = development()[1][r, -2:]
    q = h[:, 1].copy()
    q[:, :, 3:5] = h[:, 0, :, 3:5]
    live = q[:, :, 5] > 0
    counts = live.reshape(-1, 2, 5).sum(2)
    near = np.exp(-np.linalg.norm(q[:, :5, None, :3] - q[:, None, 5:, :3], axis=3) / 800) * (
        live[:, :5, None] & live[:, None, 5:]
    )

    def signal(a):
        v = (near * (a[:, :5, 5:] + a[:, 5:, :5].transpose(0, 2, 1))).astype(float)
        v /= v.sum((1, 2), keepdims=True)
        return (v.sum(2) ** 2).sum(1) - (v.sum(1) ** 2).sum(1) - 1 / counts[:, 0] + 1 / counts[:, 1]

    real = np.exp(-degrees(q) / 15)
    base = signal(real)
    np.testing.assert_allclose(base, bank["lag1"][age == 0])
    pred = {}
    supported = np.zeros(len(r), bool)
    distances = np.full((len(r), 10), np.nan)
    for _, _, tr, te in folds(d, False):
        train, check = np.isin(r, tr), np.isin(r, te)
        assert not set(series[train]) & set(series[check])
        angles = np.zeros((5, len(r), 10), dtype=float)
        ok = np.zeros_like(live)
        for name in np.unique(maps):
            for side in (0, 1):
                row, slot = np.where(live & ((maps == name) & (train | check))[:, None] & (np.arange(10) // 5 == side))
                a = row[train[row]]
                b = slot[train[row]]
                if len(a) < 5:
                    continue
                dist = cdist(q[row, slot, :3], q[a, b, :3])
                dist[series[row, None] == series[a]] = np.inf
                idx = np.argpartition(dist, 4, axis=1)[:, :5]
                gaps = np.take_along_axis(dist, idx, axis=1)
                idx = np.take_along_axis(idx, gaps.argsort(axis=1), axis=1)
                valid = np.isfinite(gaps.max(1))
                ok[row, slot] = valid
                test = check[row] & valid
                distances[row[test], slot[test]] = gaps[test].min(1)
                angles[:, row, slot] = q[a[idx], b[idx], 3].T
        valid = (ok | ~live).all(1)
        a, b = train & valid, check & valid
        supported[b] = True
        if not b.any():
            continue
        alternatives = []
        for yaw in angles:
            v = q.copy()
            v[:, :, 3] = yaw
            alternatives.append(np.exp(-degrees(v) / 15))
        typical = np.mean(alternatives, axis=0)
        features = dict(state=state, actual=np.c_[state, base])
        for name, side in (("CT", slice(5, 10)), ("T", slice(0, 5)), ("both", slice(None))):
            for tag, sub in (("one", alternatives[0]), ("five", typical)):
                temp = real.copy()
                temp[:, side] = sub[:, side]
                val = signal(temp)
                features[name + tag] = np.c_[state, val]
                if tag == "five":
                    features[name + "_joint"] = np.c_[state, val, base - val]
        for key, x in features.items():
            p = pred.setdefault(key, np.full(len(r), np.nan))
            sc = StandardScaler().fit(x[a])
            model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(x[a]), y[a])
            assert model.n_iter_.max() < 500 and np.isnan(p[b]).all()
            p[b] = model.predict_proba(sc.transform(x[b]))[:, 1]
    test = supported
    assert (r[test] < n).all()
    g = pd.factorize(series[test])[0]
    k = g.max() + 1
    w = np.random.default_rng(16).multinomial(k, np.ones(k) / k, size=5000)
    rows = []
    for name, p in pred.items():
        assert np.isfinite(p[test]).all()
        err = (y[test] - p[test]) ** 2
        diff = err - (y[test] - pred["actual"][test]) ** 2
        boot = w @ np.bincount(g, diff) / (w @ np.bincount(g))
        rows.append(
            dict(
                model=name,
                n=test.sum(),
                series=k,
                maps=len(np.unique(maps[test])),
                median_distance=np.nanmedian(distances[test]),
                brier=err.mean(),
                actual_advantage=diff.mean(),
                low=np.quantile(boot, 0.025),
                high=np.quantile(boot, 0.975),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaptypical.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
