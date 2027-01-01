"""Which part of a directed forecast transfers to opening-team victory?"""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
from worldrelaypeeknoise16 import OUT, choice, inputs, models


def run():
    d, _, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    z = features["access"]
    # Last eight added channels are speeds and closing velocities, before clock and side.
    motion = bank["own"][:, :, -10:-2]
    np.testing.assert_array_equal(np.concatenate([bank["own"][:, :, :-10], bank["own"][:, :, -2:]], 2), bank["full"])
    design = dict(
        geometry=z,
        motion=np.concatenate([z[:, :, :-2], motion, z[:, :, -2:]], 2),
        cues=bank["full"],
        no_steps=bank["move"],
        combined=bank["own"],
    )
    gear = np.rint(direct[:, [12, 15]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    assert matched.sum() == 444
    win = d.win.to_numpy(copy=True)
    extends = i // 5 == d.k.to_numpy()[:, None] // 5
    mapping = np.eye(3)[np.pad(np.where(extends, 1, 2), ((0, 0), (0, 1)))]
    observed = mapping[np.arange(n), y, 1:]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekvalue16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        _, beta = fit(np.c_[direct, observed], win, None, s, masks=masks, coefficients=True)
        logits = (direct * beta[:, :-2]).sum(1)[:, None] + np.c_[np.zeros(n), beta[:, -2:]]
        conditional = 1 / (1 + np.exp(-logits))
        valid = y < 40
        p = fit(direct, valid, None, s, masks=masks)
        q = fit(direct, observed[:, 0], None, s, masks=[(a & valid, b) for a, b in masks])
        state = dict(pooled=np.c_[1 - p, p * q, p * (1 - q)])
        for key, x in design.items():
            pred = choice(x, y, np.ones(n), masks)
            state[key] = np.einsum("np,npc->nc", pred, mapping)
        for key, event, side in [("event_only", "combined", "geometry"), ("side_only", "geometry", "combined")]:
            rate = state[event][:, 1:].sum(1)
            share = state[side][:, 1:] / state[side][:, 1:].sum(1, keepdims=True)
            state[key] = np.c_[1 - rate, rate[:, None] * share]
        loss = dict(direct=(fit(direct, win, None, s, masks=masks) - win) ** 2)
        for key, prob in state.items():
            np.testing.assert_allclose(prob.sum(1), 1)
            loss[key] = ((prob * conditional).sum(1) - win) ** 2
        refrow = old.query("split==@split and model=='side_own' and ref=='pooled'").iloc[0]
        np.testing.assert_allclose(
            [loss["combined"].mean(), loss["pooled"].mean()], [refrow.brier, refrow.baseline], atol=1e-7
        )
        for scope, keep in [("all", np.ones(n, bool)), ("matched", matched), ("remaining", ~matched)]:
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for key, ref in [
                ("combined", "direct"),
                ("combined", "pooled"),
                ("geometry", "pooled"),
                ("combined", "geometry"),
                ("motion", "geometry"),
                ("cues", "geometry"),
                ("combined", "no_steps"),
                ("combined", "cues"),
                ("event_only", "geometry"),
                ("side_only", "geometry"),
            ]:
                delta = loss[key] - loss[ref]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=keep.sum(),
                        brier=loss[key][keep].mean(),
                        baseline=loss[ref][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' and scope!='remaining'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekparts16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
