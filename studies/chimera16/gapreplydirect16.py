"""Single-stage development sequence model. All snapshot inputs are past
and current spectator features. No pair or event prediction enters a fit.
T and CT opener each have five reply classes after class zero (no opener).
Report unmasked probabilities, including impossible mass by living counts.
Log and Brier differences resample series, holding forecasts fixed.
"""

import numpy as np
import pandas as pd
from gaplanehold16 import transfer
from gapopener16 import build
from gapreplychain16 import labels
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def features(d, h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    clock = d.seconds.to_numpy() / 100
    planted = x[:, 0, 13]
    gear = [(live * x[:, :, k]).reshape(-1, 2, 5).sum(2) for k in (5, 6, 7)]
    state = np.c_[clock, planted, clock * planted, count, count == 1, count * planted[:, None], *gear]
    r, i, j, z, agg, side = build(d, h)
    start = np.r_[0, np.where(np.diff(r) > 0)[0] + 1]
    # Emphasize near, aligned and visible matchups, and projected routes.
    # Columns of z inherit gaplanes16 fields offset by three.
    weight = 0.03 + z[:, 1] * (0.3 + z[:, 3]) + z[:, 11] + 0.5 * z[:, 17] + z[:, 15] + z[:, 16]
    weight /= np.bincount(r, weight)[r]
    # T minus CT differences in health, armor, gear, speed, aim,
    # sight, flash, fire, step cues, predicted ray and readiness.
    paired = side[:, [0, 1, 2, 5, 6, 8, 9, 14, 15, 17, 19, 21, 23, 27, 33, 40, 41, 43]]
    pooled = np.add.reduceat(paired * weight[:, None], start, axis=0)
    # Distinct opponents lining up on one player versus diffuse threats.
    exposure = z[:, 11] + 0.5 * z[:, 17] + z[:, 15]
    concentration = []
    for slots in (i, j - 5):
        totals = np.bincount(5 * r + slots, exposure, minlength=len(d) * 5).reshape(-1, 5)
        concentration.extend([totals.max(1), (totals > 0).sum(1)])
    direct = np.c_[state, agg[:, 3:], pooled, np.column_stack(concentration)]
    assert np.isfinite(direct).all()
    return dict(state=state, direct=direct), count


def fit(x, y, tr, te):
    sc = StandardScaler()
    model = LogisticRegression(C=0.01, max_iter=300, tol=1e-5)
    model.fit(sc.fit_transform(x[tr]), y[tr])
    assert model.n_iter_.max() < 300
    np.testing.assert_array_equal(model.classes_, np.arange(11))
    return model.predict_proba(sc.transform(x[te]))


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    forms, count = features(d, h)
    killer, victim, reply = labels(h)
    y = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    assert ((killer < 0) == (victim < 0)).all()
    np.testing.assert_array_equal(np.unique(y), np.arange(11))
    impossible = np.zeros((len(d), 11), bool)
    for side in range(2):
        for k in (1, 2, 3, 4):
            impossible[:, 1 + 5 * side + k] = (count[:, 1 - side] == 1) | ((count[:, side] == 1) & (k in (2, 4)))
    assert not impossible[np.arange(len(y)), y].any()
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (np.arange(len(d)) >= n) == (split == "extra")
        pred = {k: np.full((len(d), 11), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            if not len(te):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            for k, x in forms.items():
                assert np.isnan(pred[k][te]).all()
                pred[k][te] = fit(x, y, tr, te)
        for p in pred.values():
            np.testing.assert_array_equal(np.isfinite(p).all(1), test)
            np.testing.assert_allclose(p[test].sum(1), 1)
            assert (p[test] > 0).all()
        r = np.flatnonzero(test)
        np.savez_compressed(OUT / f"gapreplydirect-{split}-local.npz", r=r, **{k: v[r] for k, v in pred.items()})
        group = pd.factorize(d.series.iloc[r])[0]
        m = group.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        mass = w @ np.bincount(group)
        truth = np.eye(11)[y[r]]
        baseline = {}
        for k, v in pred.items():
            p = v[r]
            losses = dict(brier=((p - truth) ** 2).sum(1), logloss=-np.log(p[np.arange(len(r)), y[r]]))
            row = dict(split=split, model=k, n=len(r), impossible=(p * impossible[r]).sum(1).mean())
            for metric, loss in losses.items():
                ref = baseline.setdefault(metric, loss)
                gain = ref - loss
                by = np.bincount(group, gain)
                low, high = np.quantile((w @ by) / mass, [0.025, 0.975])
                row[metric] = loss.mean()
                row[metric + "_gain"] = gain.mean()
                row[metric + "_low"] = low
                row[metric + "_high"] = high
                row[metric + "_improved"] = (by > 0).sum()
            for c in range(11):
                row[f"rate_{c}"] = truth[:, c].mean()
                row[f"pred_{c}"] = p[:, c].mean()
            rows.append(row)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreplydirect.csv", index=False)
    print(out.iloc[:, :14].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
