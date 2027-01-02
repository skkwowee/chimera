"""Test whether predicting trader survival transfers to opening-side victory."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekmatched16 import NAMES, OUT, history, inputs, inventory, models, pooled, projections, train


def states(d):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        remaining = f["remaining"][idx]
    state = np.zeros(len(d), int)
    ended = np.zeros(len(d), bool)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, _ = log[lo:hi].T
        dt = t - row.tick
        death = (kind == 1) & (dt > 0)
        onset = dt[death].min(initial=9999)
        first = np.flatnonzero(death & (dt == onset))
        if onset > 128 or len(first) != 1:
            continue
        k = first[0]
        if not (gun[k] == 1 and 0 <= a[k] < 10 and 0 <= b[k] < 10 and a[k] // 5 != b[k] // 5):
            continue
        if b[k] != row.k:
            state[u] = 1 if a[k] // 5 == row.k // 5 else 2
            continue
        died = np.any(death & (b == a[k]) & (dt > onset) & (dt <= onset + 128))
        state[u] = 4 if died else 3
        ended[u] = remaining[u] < onset + 128
    return state, ended


def main():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    rich = pooled(projections(d, i, j, burst["count"])["path"], i, d.k.to_numpy())
    state, ended = states(d)
    counts = (
        pd.DataFrame(dict(state=state, win=win, ended=ended))
        .groupby("state")
        .agg(n=("win", "size"), wins=("win", "sum"), ended=("ended", "sum"))
    )
    print(counts)
    counts.to_csv(OUT / "worldrelaypeektraderlife16_counts.csv")
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekmatched16_scores.csv")
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        pred = np.full((len(NAMES), len(d)), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            pred[:, te] = train(direct, rich, win, state, tr, te)
        assert np.isfinite(pred).all()
        err = dict(zip(NAMES, (pred - win) ** 2, strict=True))
        ll = dict(zip(NAMES, np.where(win, -np.log(pred), -np.log1p(-pred)).mean(1), strict=True))
        np.testing.assert_allclose(
            err["direct"].mean(),
            old.query("split==@split and model=='direct' and ref=='compact'").brier.iloc[0],
            atol=1e-6,
        )
        for key, ref in [
            ("mix", "direct"),
            ("mix", "aux"),
            ("mix", "shuffle_mix"),
            ("aux", "direct"),
            ("light_mix", "direct"),
            ("light_mix", "light_aux"),
            ("light_aux", "direct"),
        ]:
            delta = err[key] - err[ref]
            boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
            rows.append(
                dict(
                    split=split,
                    model=key,
                    ref=ref,
                    n=len(d),
                    brier=err[key].mean(),
                    baseline=err[ref].mean(),
                    delta=delta.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    logloss=ll[key],
                    base_logloss=ll[ref],
                )
            )
        print(pd.DataFrame(rows).query("split==@split").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeektraderlife16_scores.csv", index=False)


if __name__ == "__main__":
    main()
