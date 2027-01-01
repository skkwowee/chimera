"""Retrospective diagnostic only. Supply actual damage pair and attacker."""

import numpy as np
import pandas as pd
from worldrelaynet16 import OUT, field, fit, labels, observations, outcomes


def run():
    d, (_, edge, z), lag, _, _ = observations(range_grid=True, field=field)
    r = d.key.to_numpy()
    label = d.opening_pair_label.to_numpy()
    y = np.where((lag >= 16) & (lag <= 192) & (label >= 0), label, 25)
    shooter, death, _, _ = outcomes(r, y)
    targets = labels(d, r, y, lag, shooter)
    eligible = np.flatnonzero((y < 25) & (shooter >= 0))
    ordered = eligible[np.argsort(lag[eligible], kind="stable")]
    ix = ordered[np.unique(r[ordered], return_index=True)[1]]
    a = shooter[ix]
    pair = y[ix]
    t, ct = pair // 5, pair % 5 + 5
    sign = np.where(a < 5, 1, -1)
    assert np.array_equal(a, np.where(a < 5, t, ct))
    delay = death[ix, np.where(a < 5, ct, t)]
    convert = targets["convert"][ix] != 0
    retained = targets["retained"][ix] != 0
    assert (delay[convert] <= 192).all()
    print("lag quantiles", np.quantile(lag[ix], [0, 0.5, 1]))
    base = np.c_[np.ones(len(ix)), sign]

    def design(p):
        return np.c_[base, z[ix, p, 1], sign[:, None] * edge[ix, p, :5]]

    features = dict(side=base, pair=design(pair), swap=design((t + 1) % 5 * 5 + (ct + 1) % 5))
    features["no_support"] = features["pair"][:, :-2]
    rows = []
    for stage, allowed, event in [
        ("conversion", np.ones_like(convert), convert),
        ("retained", np.ones_like(convert), retained),
        ("survival", convert, retained),
        ("early_survival", convert & (delay <= 64), retained),
    ]:
        subset = d.iloc[ix[allowed]]
        s = np.unique(subset.series, return_inverse=True)[1]
        teams = subset.pair.str.split("|", regex=False)
        target = event[allowed]
        draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
        for split, fold in [("series", s % 5), ("map", subset["map"].to_numpy()), ("team", subset.pair.to_numpy())]:
            masks = []
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
                masks.append((tr, te))
            preds = {key: fit(x[allowed], target, None, s, masks=masks) for key, x in features.items()}
            loss = {k: (v - target) ** 2 for k, v in preds.items()}
            assert all(np.isfinite(v).all() for v in loss.values())
            for ref in ["side", "swap", "no_support"]:
                delta = loss["pair"] - loss[ref]
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        stage=stage,
                        split=split,
                        ref=ref,
                        rounds=len(s),
                        series=s.max() + 1,
                        events=target.sum(),
                        predicted=preds["pair"].mean(),
                        brier=loss["pair"].mean(),
                        baseline=loss[ref].mean(),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df[df.split == "series"].to_string(index=False))
    df.to_csv(OUT / "worldrelayoraclelife16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
