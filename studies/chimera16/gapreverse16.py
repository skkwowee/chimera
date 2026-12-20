"""Bidirectional development transfer check for first quiet opening signals.

Fit on the opposite pool or on both pools and exclude both teams in each test series.
Also drop its map in the maps split. In opposite-pool fits, no labels from the
test pool enter training. In pooled fits, remove the entire series.
These previously examined development pools are not fresh holdouts.
Bootstrap series, keeping forecasts fixed. Each opening gets equal weight.
Split gain into linear alignment and a quadratic penalty for shift size.
Half updates interpolate in probability space. No weights are tuned.
"""

import numpy as np
import pandas as pd
from gapcross16 import components
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, development
from gaptriad16 import triads


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r, base = r[ix], state[ix]
    history = development()[1][r]
    a, b = components(history), triads(history)
    np.testing.assert_allclose(bank["lag1"][ix], a["mixed"], atol=1e-7)
    forms = dict(
        state=base,
        mixed=np.c_[base, a["mixed"]],
        shifted=np.c_[base, a["shifted"]],
        cross=np.c_[base, a["cross"]],
        cross_CT=np.c_[base, a["cross_CT"]],
        largest_CT=np.c_[base, b["largest_CT"]],
        joint=np.c_[base, a["mixed"], a["cross_CT"]],
    )
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    pair = frame.pair.str.split("|", regex=False).apply(frozenset)
    assert (pair.map(len) == 2).all()
    assert not set(frame.series[r < n]) & set(frame.series[r >= n])
    rows = []
    for pool in ["opposite", "pooled"]:
        targets = dict(extra=r >= n, scored=r < n)
        if pool == "pooled":
            targets["all"] = np.ones(len(r), bool)
        for split in ("teams", "maps"):
            pred = np.full((len(r), len(forms)), np.nan)
            counts = np.zeros(len(r), dtype=int)
            for group, sub in frame.groupby(["series", "map"] if split == "maps" else ["series"]):
                use = sub.index.to_numpy()
                blocked = frozenset.union(*pair.iloc[use])
                train = pair.map(blocked.isdisjoint).to_numpy(copy=True)
                if pool == "opposite":
                    test = (r < n) if r[use[0]] < n else (r >= n)
                    assert test[use].all()
                    train &= ~test
                    assert not (test & train).any()
                train &= frame.series.to_numpy() != group[0]
                if split == "maps":
                    train &= frame["map"].to_numpy() != group[1]
                assert train.sum() > 0 and not train[use].any()
                assert np.isnan(pred[use]).all()
                counts[use] = train.sum()
                for k, x in enumerate(forms.values()):
                    sc = StandardScaler().fit(x[train])
                    model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(x[train]), y[train])
                    assert model.n_iter_.max() < 500
                    pred[use, k] = model.predict_proba(sc.transform(x[use]))[:, 1]
            assert np.isfinite(pred).all()
            for target, test in targets.items():
                g = pd.factorize(frame.series[test])[0]
                m = g.max() + 1
                draws = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
                den = draws @ np.bincount(g)
                err = (pred[test] - y[test, None]) ** 2
                for j, key in enumerate(forms):
                    delta = err[:, 0] - err[:, j]
                    change = pred[test, j] - pred[test, 0]
                    linear = 2 * (y[test] - pred[test, 0]) * change
                    cost = change**2
                    np.testing.assert_allclose(delta, linear - cost, atol=1e-14)
                    alignment = np.quantile(draws @ np.bincount(g, linear) / den, [0.025, 0.975])
                    half = 0.5 * linear - 0.25 * cost
                    h_lo, h_hi = np.quantile(draws @ np.bincount(g, half) / den, [0.025, 0.975])
                    total = np.bincount(g, delta)
                    lo, hi = np.quantile(draws @ total / den, [0.025, 0.975])
                    rows.append(
                        dict(
                            source=pool,
                            target=target,
                            split=split,
                            model=key,
                            rounds=test.sum(),
                            series=m,
                            min_train=counts[test].min(),
                            max_train=counts[test].max(),
                            brier=err[:, j].mean(),
                            gain=delta.mean(),
                            low=lo,
                            high=hi,
                            improved=(total > 0).sum(),
                            equal_series=(total / np.bincount(g)).mean(),
                            linear=linear.mean(),
                            linear_low=alignment[0],
                            linear_high=alignment[1],
                            penalty=cost.mean(),
                            half=half.mean(),
                            half_low=h_lo,
                            half_high=h_hi,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreverse.csv", index=False)
    print(
        out.query("model in ['mixed','cross_CT','joint'] and (source=='opposite' or target=='all')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
