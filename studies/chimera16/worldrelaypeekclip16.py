"""Candidate ammo, scope and reload indicators at the first gun death."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekcost16 import fit
from worldrelaypeeknoise16 import OUT, choice, inputs, models


def inventory(d, i, j, z):
    n = len(d)
    inv = np.empty((n, 2, 10, 3))
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            ids = g.row.to_numpy()
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            inv[g.index] = f["x"][ids, 3:5, :, 8:11]
    row = np.arange(n)[:, None]
    live = np.arange(10) != d.v.to_numpy()[:, None]
    peer = rotate(live)
    assert live[row, peer][live].all() and (peer[live] != np.where(live)[1]).all()
    ammo, reload, scope = inv[:, 1][live].T
    print(
        "live, nonpositive ammo, reloading, scoped, changed",
        len(ammo),
        sum(ammo <= 0),
        reload.sum(),
        scope.sum(),
        np.any(inv[:, 0] != inv[:, 1], axis=2)[live].sum(),
    )

    def design(state, mode):
        extra = []
        for slot in [i, j]:
            a, b, c = state[row, slot].transpose(2, 0, 1)
            if mode == "positive":
                extra.append(a > 0)
                continue
            if mode != "scope":
                extra.extend([a > 0, np.clip(a, 0, 30) / 30, b])
            if mode != "ammo":
                extra.append(c)
        pad = np.pad(np.stack(extra, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], pad, z[:, :, -2:]], axis=2)

    now = inv[:, 1]
    return dict(
        base=z,
        positive=design(now, "positive"),
        ammo=design(now, "ammo"),
        scope=design(now, "scope"),
        full=design(now, "full"),
        prior=design(inv[:, 0], "full"),
        swap=design(now[row, peer], "full"),
    )


def run():
    d, _, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    design = inventory(d, i, j, bank["own"])
    win = d.win.to_numpy(copy=True)
    k = d.k.to_numpy()[:, None]
    mapping = np.eye(3)[np.pad(np.where(i // 5 == k // 5, 1, 2), ((0, 0), (0, 1)))]
    observed = mapping[np.arange(n), y, 1:]
    truth = np.eye(41)[y]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekparts16_scores.csv")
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
        losses = {}
        for key, x in design.items():
            pred = choice(x, y, np.ones(n), masks)
            state = np.einsum("np,npc->nc", pred, mapping)
            joint = pred[:, :40]
            p = joint.sum(1)
            losses[key] = dict(
                joint=((pred - truth) ** 2).sum(1),
                event=(p - (y < 40)) ** 2,
                side=(state[:, 1] / p - observed[:, 0]) ** 2,
                winner=((state * conditional).sum(1) - win) ** 2,
            )
            losses[key]["identity"] = ((joint / p[:, None] - truth[:, :40]) ** 2).sum(1)
            for task, mask in [("follow", i == k), ("trade", j == k)]:
                target = (truth[:, :40] * mask).sum(1)
                losses[key][task] = ((joint * mask).sum(1) - target) ** 2
                if key == "base" and split == "series":
                    print(task, target.sum())
        refrow = old.query("split==@split and scope=='all' and model=='combined' and ref=='direct'").iloc[0]
        np.testing.assert_allclose(losses["base"]["winner"].mean(), refrow.brier, atol=1e-7)
        for task in losses["base"]:
            keep = y < 40 if task in ["side", "identity"] else np.ones(n, bool)
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for key, ref in [
                ("positive", "base"),
                ("full", "positive"),
                ("ammo", "base"),
                ("scope", "base"),
                ("full", "base"),
                ("full", "prior"),
                ("full", "swap"),
            ]:
                err = losses[key][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=key,
                        ref=ref,
                        n=keep.sum(),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' and (model=='full' or task=='joint')").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekclip16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
