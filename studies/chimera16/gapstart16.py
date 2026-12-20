"""Does the half-second quiet filter drive the first-snapshot lag1 signal?
Expanded development refits reproduce gaprefit16 and separately use the
earliest available sample per round with no quiet filter. Same cutoff rows
are scored under both training rules. Prior quiet means no firearm discharge
at ages 32..127, current quiet ages 0..31. Full refers to 5v5 alive.
Gear controls add freeze-end value, balance, helmet and kit sums by side.
Subgroup and paired series bootstrap comparisons are exploratory.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from gaprefit16 import OUT, LogisticRegression, StandardScaler, development, folds, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    time = d.seconds.to_numpy()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    live = h[:, -1, :, 5] > 0
    counts = live.reshape(-1, 2, 5).sum(2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"].any(2)
    quiet = ~fire[:, -1] & (counts >= 2).all(1)
    first = choose(rd, time, rd >= 0)
    later = choose(rd, time, quiet)
    assert counts[first].min() > 0
    first.sort()
    later.sort()
    same = np.intersect1d(first, later)
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 0, :, 2:6].reshape(len(d), 2, 5, 4).sum(2)
    gear = (freeze[:, 0, 0] - freeze[:, 1, 0]) / 5
    rows = []
    for policy, r in dict(earliest=first, quiet=later).items():
        x = h[r, -1].copy()
        totals = [(x[:, :, k] * live[r]).reshape(-1, 2, 5).sum(2) for k in (5, 6, 7)]
        state = np.column_stack([time[r], x[:, 0, 13], counts[r], *totals, pd.get_dummies(d.iloc[r]["map"]).to_numpy()])
        x[:, :, 3:5] = h[r, -2, :, 3:5]
        aim = np.exp(-degrees(x) / 15)
        near = np.exp(-np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3) / 800)
        p = (
            near * (aim[:, :5, 5:] + aim[:, 5:, :5].transpose(0, 2, 1)) * live[r, :5, None] * live[r, None, 5:]
        ).astype(float)
        p /= p.sum((1, 2), keepdims=True)
        signal = (p.sum(2) ** 2).sum(1) - (p.sum(1) ** 2).sum(1) - 1 / counts[r, 0] + 1 / counts[r, 1]
        test = r < n
        y = d.win.to_numpy()[r]
        series = pd.factorize(d.series.iloc[r[test]])[0]
        boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
        common = np.isin(r, same)
        full = (counts[r] == 5).all(1)
        prior = ~fire[r, :-1].any(1)
        clean = common & full & prior
        groups = dict(
            all=test,
            same=common,
            different=~common,
            full=full,
            prior_quiet=prior,
            clean=clean,
            clean_nonpistol=clean & ~np.isin(d["round"].to_numpy()[r], [1, 13]),
            clean_close=clean & (abs(gear[r]) < 1000),
            clean_T=clean & (gear[r] >= 1000),
            clean_CT=clean & (gear[r] <= -1000),
            fired=fire[r, -1],
        )
        for split in ["teams", "maps"]:
            incumbent = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r[test]]
            for model, base in dict(state=state, gear=np.c_[state, freeze[r].reshape(len(r), -1)]).items():
                pred = np.full((len(r), 2), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    a, b = np.isin(r, tr), np.isin(r, te)
                    if not b.any():
                        continue
                    assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
                    for k, v in enumerate([base, np.c_[base, signal]]):
                        sc = StandardScaler().fit(v[a])
                        fit = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(v[a]), y[a])
                        assert fit.n_iter_.max() < 500 and np.isnan(pred[b, k]).all()
                        pred[b, k] = fit.predict_proba(sc.transform(v[b]))[:, 1]
                if policy == "quiet" and model == "state":
                    cache = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
                    np.testing.assert_array_equal(cache["r"], r[test])
                    np.testing.assert_allclose(pred[test], np.c_[cache["state"], cache["lag1"]], atol=1e-7)
                gain = (pred[test, 0] - y[test]) ** 2 - (pred[test, 1] - y[test]) ** 2
                for group, mask in groups.items():
                    m = mask[test]
                    if not m.any():
                        continue
                    den = boot @ np.bincount(series[m], minlength=16)
                    num = boot @ np.bincount(series[m], weights=gain[m], minlength=16)
                    lo, hi = np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975])
                    sig = signal[test][m]
                    resid = y[test][m] - incumbent[m]
                    rows.append(
                        dict(
                            policy=policy,
                            split=split,
                            model=model,
                            group=group,
                            n=m.sum(),
                            series=np.unique(series[m]).size,
                            seconds=time[r[test][m]].mean(),
                            residual_slope=np.mean((sig - sig.mean()) * resid) / sig.std() if sig.std() > 0 else np.nan,
                            brier=((pred[test, 1][m] - y[test][m]) ** 2).mean(),
                            gain=gain[m].mean(),
                            low=lo,
                            high=hi,
                            contribution=gain[m].sum() / test.sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapstart.csv", index=False)
    print(
        out.query(
            "group in ['all','same','different','clean','clean_nonpistol'] and (policy=='earliest' or model=='state')"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
