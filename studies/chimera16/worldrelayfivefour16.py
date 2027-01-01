"""Forecast the first manpower change within three seconds of an opening kill."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort, fit


def run():
    d, lead, kind, designs, s, teams, pair, resources, change = cohort(details=True)
    win = d.win.to_numpy()
    active = lead <= 192
    changed = active & (change != 0)
    extend = changed & (change == 1)
    y = np.where(extend, 2, np.where(changed, 1, 0))
    assert (y[kind.astype(bool) & active] == 1).all()
    print("no death, ambiguous, 4v4, 5v3", sum(~active), sum(active & ~changed), sum(y == 1), sum(y == 2))
    print("opener wins by class", np.bincount(y, weights=win))
    print("zero equipment totals", sum((resources[:, [2, 5]] == 0).any(1)))
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelayparitywin16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        records = {}
        transitions = {}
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
            pool = designs["pool"][ids]
            x = np.c_[pool, resources[ids]]
            detailed = np.c_[designs["actual"][ids], resources[ids]]
            target = win[ids]
            for name, z in [("pool", pool), ("resources", x), ("detailed", detailed)]:
                p = fit(z, changed[ids], None, g, masks=masks)
                q = fit(z, extend[ids], None, g, masks=[(u & changed[ids], v) for u, v in masks])
                prob = np.c_[1 - p, p * (1 - q), p * q]
                np.testing.assert_allclose(prob.sum(1), 1)
                transitions.setdefault(name, np.full((len(s), 3), np.nan))[te] = prob[b]
                records.setdefault(name, np.full(len(s), np.nan))[te] = fit(z, target, None, g, masks=[(a, b)])[b]
                if name == "resources":
                    for key, features in [
                        ("only", np.c_[np.ones(len(x)), prob[:, 1:]]),
                        ("stack", np.c_[x, prob[:, 1:]]),
                    ]:
                        records.setdefault(key, np.full(len(s), np.nan))[te] = fit(
                            features, target, None, g, masks=[(a, b)]
                        )[b]
                    indicators = np.zeros((len(x), 2))
                    indicators[a] = np.eye(3)[y[ids[a]], 1:]
                    _, beta = fit(np.c_[x, indicators], target, None, g, masks=[(a, b)], coefficients=True)
                    logits = (x[b] * beta[b, :-2]).sum(1)[:, None] + np.c_[np.zeros(b.sum()), beta[b, -2:]]
                    records.setdefault("mixture", np.full(len(s), np.nan))[te] = (prob[b] / (1 + np.exp(-logits))).sum(
                        1
                    )
            for key in ["resources", "detailed"]:
                joint = transitions[key][te]
                records.setdefault("mix_" + key, np.full(len(s), np.nan))[te] = (joint / (1 + np.exp(-logits))).sum(1)
        np.testing.assert_allclose(records.pop("mix_resources"), records["mixture"])
        np.testing.assert_allclose(
            ((records["pool"] - win) ** 2).mean(),
            old.query("split==@split and model=='direct'").baseline.iloc[0],
            atol=1e-7,
        )
        for task, bank, truth in [("winner", records, win), ("next", transitions, np.eye(3)[y])]:
            losses = {key: ((pred - truth) ** 2).reshape(len(s), -1).sum(1) for key, pred in bank.items()}
            assert all(np.isfinite(v).all() for v in losses.values())
            for name in bank:
                if name == "pool":
                    continue
                ref = "mixture" if name == "mix_detailed" else "pool" if name == "resources" else "resources"
                delta = losses[name] - losses[ref]
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(s),
                        brier=losses[name].mean(),
                        baseline=losses[ref].mean(),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelayfivefour16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
