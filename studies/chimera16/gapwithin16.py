"""First quiet snapshots, regulation rounds only. No outcome-based selection.
Within a demo-half, both teams stay on their assigned sides. Demo-only
contrasts separately allow the side swap. Every unordered pair contributes
1 / group size to squared differences, equivalent to centered sums of squares.
Paired gain measures reduction in mean squared probability-difference error,
not ordinary per-round Brier. Compare expanded held predictions only.
Residual slopes use T outcome minus incumbent and raw signal per regulation
SD. Trend removes separate linear round trends within each half. Gear adds
current side totals and freeze equipment and money, fitting nuisance terms
on the descriptive sample. Bootstrap resamples series and recomputes slopes.
No forecast inputs use these retrospective controls.
"""

import numpy as np
import pandas as pd
from gapcross16 import components
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, development, folds


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r = r[ix]
    state = state[ix]
    use = r < n
    y = d.win.to_numpy()[r].astype(float)
    vals = components(development()[1][r])
    signals = dict(lag1=bank["lag1"][ix], cross_CT=vals["cross_CT"])
    np.testing.assert_allclose(signals["lag1"], vals["mixed"], atol=1e-7)
    reg = use & (d["round"].to_numpy()[r] <= 24)
    sub = d.iloc[r[reg]].reset_index(drop=True)
    rnd = sub["round"].to_numpy()
    demo = sub.groupby(["series", "demo"]).ngroup().to_numpy()
    half = 2 * demo + (rnd > 12)
    ser = pd.factorize(sub.series)[0]
    assert len(np.unique(ser)) == 16
    gear = (
        np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r[reg], 0, :, 2:4]
        .reshape(-1, 2, 5, 2)
        .sum(2)
        .reshape(-1, 4)
    )
    context = StandardScaler().fit_transform(np.c_[state[reg, :10], gear])
    draws = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=3000)
    weights = np.vstack([np.ones(16), draws])
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(cache["r"], r[use])
        pred = np.full(len(r), np.nan)
        x = np.c_[state, signals["cross_CT"]]
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            sc = StandardScaler().fit(x[a])
            fit = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(x[a]), y[a])
            assert fit.n_iter_.max() < 500 and np.isnan(pred[b]).all()
            pred[b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
        ref = pd.read_csv(OUT / "gapcross.csv").query("archive=='expanded' and model=='cross_CT'").set_index("split")
        np.testing.assert_allclose(np.mean((pred[use] - y[use]) ** 2), ref.loc[split, "brier"], atol=1e-8)
        resid = y[reg] - np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r[reg]]
        base = y[reg] - cache["state"][reg[use]]
        for label, score in signals.items():
            v = score[reg] / score[reg].std()
            err = y[reg] - (pred[reg] if label == "cross_CT" else cache["lag1"][reg[use]])
            for scope, group, mask in [
                ("demo", demo, rnd > 0),
                ("half", half, rnd > 0),
                ("nonpistol", half, ~np.isin(rnd, [1, 13])),
                ("first_half", half, rnd <= 12),
                ("second_half", half, rnd > 12),
            ]:
                ii, jj = np.where(np.triu((group[:, None] == group) & mask[:, None] & mask, 1))
                assert (ser[ii] == ser[jj]).all()
                w = 1 / np.bincount(group[mask])[group[ii]]
                diff = (base[ii] - base[jj]) ** 2 - (err[ii] - err[jj]) ** 2
                gain = (weights @ np.bincount(ser[ii], weights=w * diff, minlength=16)) / (
                    weights @ np.bincount(ser[ii], weights=w, minlength=16)
                )
                lo, hi = np.quantile(gain[1:], [0.025, 0.975])
                for mode in ["raw", "gear", "trend_gear"]:
                    mat = np.c_[v, context, resid] if mode != "raw" else np.c_[v, resid]
                    blocks = np.zeros((16, mat.shape[1], mat.shape[1]))
                    for g in np.unique(group[mask]):
                        m = mask & (group == g)
                        design_matrix = np.ones((m.sum(), 1))
                        if mode == "trend_gear":
                            design_matrix = np.c_[design_matrix, rnd[m]]
                        q = mat[m] - design_matrix @ np.linalg.lstsq(design_matrix, mat[m], rcond=None)[0]
                        blocks[ser[m][0]] += q.T @ q
                    sums = np.einsum("ij,jkl->ikl", weights, blocks)
                    beta = np.linalg.solve(sums[:, :-1, :-1] + np.eye(mat.shape[1] - 1) * 1e-7, sums[:, :-1, -1:])[
                        :, 0, 0
                    ]
                    l, h = np.quantile(beta[1:], [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            signal=label,
                            scope=scope,
                            controls=mode,
                            rounds=mask.sum(),
                            groups=len(np.unique(group[mask])),
                            pairs=len(ii),
                            slope=beta[0],
                            low=l,
                            high=h,
                            pair_gain=gain[0],
                            pair_low=lo,
                            pair_high=hi,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapwithin.csv", index=False)
    print(out.query("scope=='half' or (split=='maps' and controls=='trend_gear')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
