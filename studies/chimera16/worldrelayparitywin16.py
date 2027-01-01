"""Predict opening killer team win from nested next-death probabilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort, fit


def run():
    d, lead, kind, designs, s, teams, pair = cohort()
    y = np.where(lead <= 192, kind, 0)
    win = d.win.to_numpy()
    eq = y > 0
    z = designs["actual"]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelayparity16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        records = {}
        check = np.full((len(s), 3), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            ids = np.flatnonzero(tr | te)
            a, b = tr[ids], te[ids]
            g = s[ids]
            inner = g % 4
            masks = [(a, b)] + [(a & (inner != h), a & (inner == h)) for h in np.unique(inner[a])]
            x = z[ids]
            target = win[ids]
            p = fit(x, eq[ids], None, g, masks=masks)
            q = fit(x, y[ids] == 1, None, g, masks=[(u & eq[ids], v) for u, v in masks])
            prob = np.c_[1 - p, p * q, p * (1 - q)]
            assert np.isfinite(prob).all()
            check[te] = prob[b]
            forecasts = {}
            for name, features in dict(
                pool=designs["pool"][ids],
                direct=x,
                any_equalizer=np.c_[x, p],
                stack=np.c_[x, prob[:, 1:]],
                only=np.c_[np.ones(len(x)), prob[:, 1:]],
            ).items():
                forecasts[name] = fit(features, target, None, g, masks=[(a, b)])[b]
            # Train conditional logits with observed transitions on training rows only.
            # Evaluate each possible state on every test row, integrating over forecasts.
            observed = np.zeros((len(x), 2))
            observed[a] = np.eye(3)[y[ids[a]], 1:]
            for name, state, interaction in [
                ("mixture", x, False),
                ("compact", designs["pool"][ids], False),
                ("side", designs["pool"][ids], True),
            ]:
                side = 2 * state[:, 1:2] - 1
                event = np.c_[observed, observed * side] if interaction else observed
                _, beta = fit(np.c_[state, event], target, None, g, masks=[(a, b)], coefficients=True)
                width = state.shape[1]
                change = beta[b, width : width + 2].copy()
                if interaction:
                    change += side[b] * beta[b, width + 2 :]
                logits = (state[b] * beta[b, :width]).sum(1)[:, None] + np.c_[np.zeros(b.sum()), change]
                forecasts[name] = (prob[b] / (1 + np.exp(-logits))).sum(1)
            for name, pred in forecasts.items():
                records.setdefault(name, np.full(len(s), np.nan))[te] = pred
        loss = ((check - np.eye(3)[y]) ** 2).sum(1)
        np.testing.assert_allclose(
            loss.mean(),
            old.query("split==@split and ticks==192 and task=='joint' and ref=='pool'").brier.iloc[0],
            atol=1e-7,
        )
        assert all(np.isfinite(v).all() for v in records.values())
        for name, ref in [
            ("direct", "pool"),
            ("any_equalizer", "direct"),
            ("stack", "direct"),
            ("stack", "any_equalizer"),
            ("mixture", "direct"),
            ("mixture", "only"),
            ("compact", "pool"),
            ("side", "pool"),
            ("side", "compact"),
            ("only", "direct"),
        ]:
            err = (records[name] - win) ** 2
            delta = err - (records[ref] - win) ** 2
            boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=len(s),
                    observed=win.mean(),
                    predicted=records[name].mean(),
                    brier=err.mean(),
                    baseline=(err - delta).mean(),
                    delta=delta.mean(),
                    low=lo,
                    high=hi,
                )
            )
    df = pd.DataFrame(rows)
    print(df.query("ref=='direct' or ref=='pool'").to_string(index=False))
    df.to_csv(OUT / "worldrelayparitywin16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
