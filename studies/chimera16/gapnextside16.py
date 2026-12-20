"""First quiet snapshot. Does lag1 forecast the next damaging side?

Expanded development folds. Fit three outcomes jointly: no unique first
side in ticks 1..192 (including ties), T first, CT first. Multiclass Brier
is summed across the three classes. Conditional side Brier is binary
among observed untied hits only. Round winner probabilities are frozen
gaprefit forecasts trained without the future strata. Within-stratum
comparisons are retrospective and cannot identify mediation. Lead is to
first opposing firearm damage. Bootstrap resamples scored series jointly.
"""

import numpy as np
import pandas as pd
from gaprefit16 import design
from history16 import OUT, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    r, state, x = r[age == 0], state[age == 0], bank["lag1"][age == 0]
    test = r < n
    assert test.sum() == 772
    lag = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    side = np.where((lag > 0) & (lag <= 192), lag, 193).reshape(len(r), 2, -1).min(2)
    labels = np.select([side[:, 0] < side[:, 1], side[:, 1] < side[:, 0]], [1, 2], default=0)
    y = labels[test]
    first = side[test].min(1)
    win = d.win.to_numpy()[r[test]]
    unique = y != 0
    none = first == 193
    all_rows = first > 0
    group = pd.factorize(d.series.iloc[r[test]])[0]
    count = group.max() + 1
    w = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
    rows = []

    def interval(m, diff):
        draws = w @ np.bincount(group[m], weights=diff, minlength=count)
        mass = w @ np.bincount(group[m], minlength=count)
        return np.quantile(draws[mass > 0] / mass[mass > 0], [0.025, 0.975])

    for split in ("teams", "maps"):
        ref = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(r[test], ref["r"])
        forecasts = {key: np.full((len(r), 3), np.nan) for key in ("state", "lag1")}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for key, values in dict(state=state, lag1=np.c_[state, x]).items():
                sc = StandardScaler().fit(values[a])
                model = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(values[a]), labels[a])
                assert model.n_iter_.max() < 500 and np.isnan(forecasts[key][b]).all()
                np.testing.assert_array_equal(model.classes_, np.arange(3))
                forecasts[key][b] = model.predict_proba(sc.transform(values[b]))
        base, p = [forecasts[k][test] for k in ("state", "lag1")]
        np.testing.assert_allclose(p.sum(1), 1)
        tasks = [
            ("first_side", "all", all_rows, np.eye(3)[y], base, p),
            ("T_first", "all", all_rows, y == 1, base[:, 1], p[:, 1]),
            ("CT_first", "all", all_rows, y == 2, base[:, 2], p[:, 2]),
            ("T_given_hit", "unique", unique, y == 1, base[:, 1] / base[:, 1:].sum(1), p[:, 1] / p[:, 1:].sum(1)),
        ]
        for scope, mask in dict(all=all_rows, no_damage=none, damage=~none, T_first=y == 1, CT_first=y == 2).items():
            tasks.append(("T_win", scope, mask, win, ref["state"], ref["lag1"]))
        for task, scope, m, target, a, b in tasks:
            s = (a[m] - target[m]) ** 2
            t = (b[m] - target[m]) ** 2
            if s.ndim == 2:
                s, t = s.sum(1), t.sum(1)
            diff = s - t
            low, high = interval(m, diff)
            hit = m & ~none
            binary = target.ndim == 1
            slope = sl = sh = np.nan
            if binary:
                v = x[test][m]
                prod = (v - v.mean()) / v.std() * (target[m] - a[m])
                slope = prod.mean()
                sl, sh = interval(m, prod)
            rows.append(
                dict(
                    split=split,
                    task=task,
                    scope=scope,
                    n=m.sum(),
                    coverage=m.mean(),
                    T_first=(m & (y == 1)).sum(),
                    CT_first=(m & (y == 2)).sum(),
                    ties=(hit & ~unique).sum(),
                    median_hit_s=np.median(first[hit]) / 64 if hit.any() else np.nan,
                    half_second=(hit & (first >= 32)).sum(),
                    one_second=(hit & (first >= 64)).sum(),
                    rate=target[m].mean() if binary else np.nan,
                    state=s.mean(),
                    lag1=t.mean(),
                    gain=diff.mean(),
                    low=low,
                    high=high,
                    state_residual_per_sd=slope,
                    slope_low=sl,
                    slope_high=sh,
                    correct_state=((a[m] >= 0.5) == target[m]).sum() if task == "T_given_hit" else np.nan,
                    correct_lag=((b[m] >= 0.5) == target[m]).sum() if task == "T_given_hit" else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapnextside.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
