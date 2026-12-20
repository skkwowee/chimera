"""Does opening lagged aim predict a subsequent recorded bomb plant?

Use the first eligible quiet snapshot before a plant, with gaprefit16
expanded training folds and state. No region or carrier-history filter.
Plant timestamps are labels only. Winner strata use predictions frozen
before stratification and describe outcomes retrospectively. Series
bootstrap holds the fitted predictions fixed. No mediation inference.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gaprefit16 import design
from history16 import DEST, OUT, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def audit(d):
    delay = np.load(OUT / "plantregion-local.npz")["delay"]
    remaining = round_limits(d)
    tick = np.full(len(d), np.nan)
    for (series, demo), idx in d.groupby(["series", "demo"]).indices.items():
        log = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        tick[idx] = log[d["round"].to_numpy()[idx] - 1, 0]
    dt = tick - 64 * d.seconds.to_numpy()
    np.testing.assert_array_equal(np.where(dt > 0, dt / 64, np.inf), delay)
    assert (dt[np.isfinite(dt)] <= remaining[np.isfinite(dt)]).all()
    short = np.load(OUT / "objective-labels-local.npy")[:, :, 0].max(1)
    np.testing.assert_array_equal(np.where(delay <= 5, delay * 64, 0), short)
    return delay, dt


def main():
    d, n, r, _, age, state, bank = design()
    delay, dt = audit(d)
    initial = age == 0
    use = initial & (state[:, 1] == 0)
    assert not ((dt[r[use]] <= 0) & np.isfinite(dt[r[use]])).any()
    print("excluded postplant", (initial & ~use).sum())
    r, state, x = r[use], state[use], bank["lag1"][use]
    plant = np.isfinite(delay[r])
    test = r < n
    m = plant[test]
    y = d.win.to_numpy()[r[test]]
    group = pd.factorize(d.series.iloc[r[test]])[0]
    count = group.max() + 1
    w = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
    rows = []
    for split in ("teams", "maps"):
        frozen = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        sub = np.isin(frozen["r"], r[test])
        np.testing.assert_array_equal(frozen["r"][sub], r[test])
        pred = {k: np.full(len(r), np.nan) for k in ("state", "lag1")}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            if split == "maps":
                assert not set(d["map"].iloc[r[a]]) & set(d["map"].iloc[r[b]])
            for key, values in dict(state=state, lag1=np.c_[state, x]).items():
                sc = StandardScaler().fit(values[a])
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(values[a]), plant[a])
                assert model.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                pred[key][b] = model.predict_proba(sc.transform(values[b]))[:, 1]
        assert all(np.isfinite(p[test]).all() for p in pred.values())
        for target, scope, mask in [
            ("plant", "all", test[test]),
            ("T_win", "all", test[test]),
            ("T_win", "planted", m),
            ("T_win", "unplanted", ~m),
        ]:
            if target == "plant":
                a, b = pred["state"][test], pred["lag1"][test]
                truth = m
            else:
                a, b = frozen["state"][sub], frozen["lag1"][sub]
                truth = y
            diff = (a - truth) ** 2 - (b - truth) ** 2
            u = x[test][mask]
            assoc = (u - u.mean()) / u.std() * (truth[mask] - a[mask])
            series = group[mask]
            den = w @ np.bincount(series, minlength=count)
            gains = w @ np.bincount(series, weights=diff[mask], minlength=count) / den
            slopes = w @ np.bincount(series, weights=assoc, minlength=count) / den
            lo, hi = np.quantile(gains, [0.025, 0.975])
            sl, sh = np.quantile(slopes, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    target=target,
                    scope=scope,
                    rounds=mask.sum(),
                    plants=m[mask].sum(),
                    t_wins=y[mask].sum(),
                    rate=truth[mask].mean(),
                    extra_rounds=(~test).sum(),
                    extra_plants=plant[~test].sum(),
                    median_plant_delay=np.median(delay[r[test][m & mask]]) if (m & mask).any() else np.nan,
                    state=((a - truth) ** 2)[mask].mean(),
                    lag1=((b - truth) ** 2)[mask].mean(),
                    gain=diff[mask].mean(),
                    low=lo,
                    high=hi,
                    positive=(np.bincount(series, weights=diff[mask]) > 0).sum(),
                    residual_per_sd=assoc.mean(),
                    assoc_low=sl,
                    assoc_high=sh,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconvert.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
