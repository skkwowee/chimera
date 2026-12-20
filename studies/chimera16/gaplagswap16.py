"""First quiet expanded refit with lag-matched teammate yaw controls.

Keep current positions and half-second-old pitch fixed. Shuffle only lagged
yaw among currently living teammates. Each shift receives an independent
model fit. Mean averages signals before fitting as in gapyaw16.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaprefit16 import design
from history16 import OUT, development, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    use = age == 0
    r, state = r[use], state[use]
    y = d.win.to_numpy()[r]
    x = development()[1][r, -2:].copy()
    q = x[:, 1].copy()
    q[:, :, 3:5] = x[:, 0, :, 3:5]
    live = q[:, :, 5] > 0
    assert (x[:, 0, :, 5][live] > 0).all()
    counts = live.reshape(-1, 2, 5).sum(2)
    near = np.exp(-np.linalg.norm(q[:, :5, None, :3] - q[:, None, 5:, :3], axis=3) / 800) * (
        live[:, :5, None] & live[:, None, 5:]
    )

    def signal(v):
        a = np.exp(-degrees(v) / 15)
        mass = (near * (a[:, :5, 5:] + a[:, 5:, :5].transpose(0, 2, 1))).astype(float)
        mass /= mass.sum((1, 2), keepdims=True)
        return (mass.sum(2) ** 2).sum(1) - (mass.sum(1) ** 2).sum(1) - 1 / counts[:, 0] + 1 / counts[:, 1]

    base = signal(q)
    np.testing.assert_allclose(base, bank["lag1"][use])
    features = dict(lag1=base)
    for name, s in dict(both=live, T=live & (np.arange(10) < 5), CT=live & (np.arange(10) >= 5)).items():
        row, slot = np.where(s)
        side = slot // 5
        rank = np.cumsum(live.reshape(-1, 2, 5), axis=2)[row, side, slot % 5] - 1
        size = counts[row, side]
        choices = []
        for k in range(4):
            peer = np.arange(len(row)) - rank + (rank + 1 + k % (size - 1)) % size
            assert ((row[peer] == row) & (slot[peer] != slot) & (side[peer] == side)).all()
            v = q.copy()
            v[row, slot, 3] = q[row, slot[peer], 3]
            choices.append(signal(v))
            features[f"{name}_{k + 1}"] = choices[-1]
        features[name + "_mean"] = np.mean(choices, axis=0)
    rows = []
    test = r < n
    g = pd.factorize(d.series.iloc[r[test]])[0]
    m = g.max() + 1
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    mass = w @ np.bincount(g)
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(ref["r"], r[test])
        scores = {k: np.full(len(r), np.nan) for k in features}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for key, value in features.items():
                x = np.c_[state, value]
                sc = StandardScaler().fit(x[a], sample_weight=np.ones(a.sum()))
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(x[a]), y[a])
                assert model.n_iter_.max() < 500 and np.isnan(scores[key][b]).all()
                scores[key][b] = model.predict_proba(sc.transform(x[b]))[:, 1]
        np.testing.assert_allclose(scores["lag1"][test], ref["lag1"], atol=1e-6)
        for key, p in scores.items():
            err = (p[test] - y[test]) ** 2
            diff = err - (ref["lag1"] - y[test]) ** 2
            draw = w @ np.bincount(g, diff) / mass
            low, high = np.quantile(draw, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=key,
                    n=test.sum(),
                    brier=err.mean(),
                    lag_advantage=diff.mean(),
                    low=low,
                    high=high,
                    positive=(np.bincount(g, diff) > 0).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplagswap.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
