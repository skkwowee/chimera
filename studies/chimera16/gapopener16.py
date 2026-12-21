"""Exclusive first deaths on development snapshots. All kill types count.

Forecast P(unique first opposing kill) times a conditional distribution
over every living T-CT pair times conditional killer direction. Conditional
models train only with realized openers in the training fold but predict
all test options. The control replaces only pair allocation by normalized
held any-firearm-damage scores. Every other outcome shares one residual
class. Fixed-score bootstrap resamples series, equal snapshot weights.
"""

import numpy as np
import pandas as pd
from gapcascade16 import opening
from gaplanehold16 import transfer
from gaplanes16 import inputs
from gappairside16 import directional
from gapreadyfirst16 import readiness
from history16 import OUT, development, folds, load_forecasts
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def logistic(x, y, a, b):
    sc = StandardScaler()
    fit = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(x[a]), y[a])
    assert fit.n_iter_.max() < 300
    return fit.predict_proba(sc.transform(x[b]))[:, 1]


def softmax(z, g):
    peak = np.full(g.max() + 1, -np.inf)
    np.maximum.at(peak, g, z)
    v = np.exp(z - peak[g])
    return v / np.bincount(g, v)[g]


def conditional(x, y, r, a, b):
    sc = StandardScaler()
    z = np.ascontiguousarray(sc.fit_transform(x[a]), dtype=float)
    label = y[a]
    group = r[a]
    assert (np.bincount(group, label)[group] == 1).all()

    def objective(beta):
        p = softmax(z @ beta, group)
        return -np.log(p[label]).sum() + 5 * (beta @ beta), (p - label) @ z + 10 * beta

    fit = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    assert fit.success
    return softmax(sc.transform(x[b]) @ fit.x, r[b])


def build(d, h):
    r, models, _ = inputs(d, h)
    live = h[:, -1, :, 5] > 0
    rr, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    np.testing.assert_array_equal(rr, r)
    x = models["forward"]
    hp = h[:, -1, :, 5]
    low = np.minimum(hp[r, i], hp[r, j]) / 100
    z = np.c_[x[:, 3:], low, low * x[:, 6], low * x[:, 20]]
    start = np.r_[0, np.where(np.diff(r) > 0)[0] + 1]
    peaks = z[:, [1, 3, 5, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 24]]
    agg = np.c_[
        x[start, :3],
        np.maximum.reduceat(peaks, start, axis=0),
        np.add.reduceat(peaks, start, axis=0),
        np.minimum.reduceat(low, start),
    ]
    sides = np.c_[directional(h, r, i, j)["forward"], readiness(h, r, i, j)["now"]]
    return r, i, j, z, agg, sides


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, z, agg, sides = build(d, h)
    attacker, victim, _ = opening(h)
    event = attacker >= 0
    label = (np.minimum(attacker, victim)[r] == i) & (np.maximum(attacker, victim)[r] == j)
    np.testing.assert_array_equal(np.bincount(r, label), event)
    tkill = attacker[r] == i
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        mass = np.full(len(d), np.nan)
        pair = np.full(len(r), np.nan)
        side = np.full(len(r), np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            if not len(te):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            assert np.isnan(pair[b]).all()
            mass[te] = logistic(agg, event, tr, te)
            pair[b] = conditional(z, label, r, a & event[r], b)
            side[b] = logistic(sides, tkill, a & label, b)
        assert np.array_equal(test, np.isfinite(pair))
        path = "gapallocx-extra" if split == "extra" else "gaplanes-" + split
        with np.load(OUT / (path + "-local.npz")) as f:
            for key, v in dict(r=r, i=i, j=j).items():
                np.testing.assert_array_equal(f[key], v[test])
            norm = f["forward"]
        rr = r[test]
        norm = norm / np.bincount(rr, norm)[rr]
        direction = np.c_[side[test], 1 - side[test]]
        pred = {}
        for key, p in dict(first=pair[test], normalized=norm).items():
            v = direction * (p * mass[rr])[:, None]
            sums = np.bincount(rr, v.sum(1))[rr]
            assert (v > 0).all() and (sums < 1).all()
            np.testing.assert_allclose(sums, mass[rr])
            pred[key] = v
        np.savez_compressed(OUT / f"gapopener-{split}-local.npz", r=rr, i=i[test], j=j[test], **pred)
        rows.extend(audit(d, split, rr, label[test], tkill[test], event, mass, pred))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapopener.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


def audit(d, split, r, label, tkill, event, mass, pred):
    rows = []
    ix, g = np.unique(r, return_inverse=True)
    y = event[ix]
    p = mass[ix]
    series = pd.factorize(d.series.iloc[ix])[0]
    m = series.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    target = 2 * np.flatnonzero(label) + (~tkill[label]).astype(int)
    np.testing.assert_array_equal(g[label], np.where(y)[0])
    start = 2 * np.r_[0, np.where(np.diff(g) > 0)[0] + 1]
    losses = {}
    for name, v in pred.items():
        flat = v.ravel()
        prob = 1 - p
        prob[y] = flat[target]
        best = np.maximum.reduceat(flat, start)
        top = np.zeros(len(ix))
        top[y] = flat[target] == best[y]
        pair = np.zeros(len(ix))
        pair[y] = v[label].sum(1) == np.maximum.reduceat(v.sum(1), start // 2)[y]
        brier = 1 - 2 * prob + (1 - p) ** 2 + np.add.reduceat(flat**2, start)
        losses[name] = dict(brier=brier, logloss=-np.log(prob), correct=top, best=best, pair=pair)
    for scope, ok in dict(
        all=ix >= 0, low=p < 0.1, mid=(p >= 0.1) & (p < 0.3), high=(p >= 0.3) & (p < 0.6), very_high=p >= 0.6
    ).items():
        if not ok.any():
            continue
        group = series[ok]
        den = boot @ np.bincount(group, minlength=m)
        for name, a in losses.items():
            row = dict(
                split=split,
                scope=scope,
                model=name,
                n=ok.sum(),
                events=y[ok].sum(),
                forecast=p[ok].mean(),
                rate=y[ok].mean(),
                mass_brier=((p[ok] - y[ok]) ** 2).mean(),
                best=a["best"][ok].mean(),
                correct=a["correct"][ok].mean(),
                pair_given_event=a["pair"][ok & y].mean(),
                directed_given_event=a["correct"][ok & y].mean(),
            )
            for key in ["logloss", "brier"]:
                diff = losses["normalized"][key][ok] - a[key][ok]
                by = np.bincount(group, diff, minlength=m)
                lo, hi = np.quantile((boot @ by)[den > 0] / den[den > 0], [0.025, 0.975])
                row[key] = a[key][ok].mean()
                row[key + "_gain"] = diff.mean()
                row[key + "_low"] = lo
                row[key + "_high"] = hi
                row[key + "_improved"] = (by > 0).sum()
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
