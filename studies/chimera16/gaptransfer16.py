"""First quiet snapshots, extra-only train folds replicated from gaprefit16.
Gain = 2 E[(y-state)*shift] - E[shift^2]. Separate mean calibration shift
and within-map covariance, centering by held map, not training fold.
All coefficients are averaged over scored calls. Raw association is the
point-biserial correlation before adjusting for state. Descriptive only.
"""

import numpy as np
import pandas as pd
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, folds


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    x = np.c_[state[ix], bank["lag1"][ix]]
    r = r[ix]
    y = d.win.to_numpy()[r]
    score = r < n
    maps = d["map"].to_numpy()[r[score]]
    rows = []
    for split in ("teams", "maps"):
        pred = np.full((len(r), 2), np.nan)
        detail = np.full((len(r), 5), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = (r >= n) & np.isin(r, tr)
            b = np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            if split == "maps":
                assert not set(d["map"].iloc[r[a]]) & set(d["map"].iloc[r[b]])
            for k, z in enumerate([x[:, :-1], x]):
                sc = StandardScaler().fit(z[a], sample_weight=np.ones(a.sum()))
                model = LogisticRegression(C=0.03, max_iter=500).fit(
                    sc.transform(z[a]), y[a], sample_weight=np.ones(a.sum())
                )
                assert model.n_iter_.max() < 500
                pred[b, k] = model.predict_proba(sc.transform(z[b]))[:, 1]
                if k == 1:
                    beta = model.coef_[0, -1]
                    detail[b] = (
                        a.sum(),
                        np.corrcoef(y[a], z[a, -1])[0, 1],
                        beta,
                        beta / sc.scale_[-1],
                        np.unique(d.series.iloc[r[a]]).size,
                    )
        cached = np.load(OUT / f"gaprefit-{split}-first-extra-local.npz")
        np.testing.assert_array_equal(cached["r"], r[score])
        np.testing.assert_allclose(pred[score], np.c_[cached["state"], cached["lag1"]], atol=1e-7)
        p, q = pred[score].T
        size, corr, beta, raw, series = detail[score].T
        delta = q - p
        err = y[score] - p
        gain = err**2 - (err - delta) ** 2
        de = pd.Series(delta).groupby(maps).transform("mean").to_numpy()
        re = pd.Series(err).groupby(maps).transform("mean").to_numpy()
        shift = 2 * de * re - de**2
        within = 2 * (delta - de) * (err - re) - (delta - de) ** 2
        for name in ["all", *np.unique(maps)]:
            m = (maps == name) | (name == "all")
            np.testing.assert_allclose((shift + within)[m].mean(), gain[m].mean(), atol=1e-10)
            rows.append(
                dict(
                    split=split,
                    map=name,
                    rounds=m.sum(),
                    train_n=size[m].mean(),
                    series=series[m].mean(),
                    train_corr=corr[m].mean(),
                    beta=beta[m].mean(),
                    min_beta=beta[m].min(),
                    max_beta=beta[m].max(),
                    raw_beta=raw[m].mean(),
                    test_corr=np.corrcoef(x[score, -1][m], y[score][m])[0, 1],
                    state=np.mean(err[m] ** 2),
                    lag1=np.mean((err[m] - delta[m]) ** 2),
                    gain=gain[m].mean(),
                    mean_shift=shift[m].mean(),
                    within=within[m].mean(),
                    contribution=gain[m].sum() / len(gain),
                    omit=gain[~m].mean() if (~m).any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaptransfer.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
