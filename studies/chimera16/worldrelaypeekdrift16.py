"""Does actual lateral movement predict which team takes the next casualty?"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekcost16 import OUT, cohort, fit, reach


def movement(d, x, friends, m):
    old = np.empty_like(x[:, :, :3])
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as z:
            ids = g.row.to_numpy()
            pos = z["x"][ids, :5]
            np.testing.assert_array_equal(pos[:, 4], x[g.index])
            assert (pos[:, 1, :, 5] > 0).all()
            old[g.index] = pos[:, 1, :, :3]
    velocity = (x[:, :, :3] - old) * 4
    peer = rotate(friends | m)
    rotated = velocity[np.arange(len(d))[:, None], peer]
    scores = {key: np.zeros((len(d), 10, 10)) for key in ["toward", "reverse", "swap", "speed"]}

    def collect(r, i, j, side, shift, ok):
        if not shift:
            return
        scale = ok * np.exp(-abs(shift) / 100)
        v = velocity[r, i]
        proj = (v * side).sum(1) * np.sign(shift)
        wrong = (rotated[r, i] * side).sum(1) * np.sign(shift)
        for name, amount in [
            ("toward", proj),
            ("reverse", -proj),
            ("swap", wrong),
            ("speed", np.linalg.norm(v[:, :2], axis=1)),
        ]:
            scores[name][r, i, j] = np.maximum(scores[name][r, i, j], scale * np.clip(amount / 200, 0, 1))

    return collect, scores


def run():
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True, geometry=lambda *args: args)
    x, visible, angle, friends, m = designs["geometry"]
    collect, scores = movement(d, x, friends, m)
    ext = reach(d, x, visible, angle, friends, m, collect=collect)

    def summarize(v):
        return np.column_stack([(v * us[:, :, None] * ~visible).max((1, 2)) for us in [friends, m]])

    motion = {key: summarize(v) for key, v in scores.items()}
    print("positive approach by team", (motion["toward"] > 0).sum(0))
    y = d.win.to_numpy(copy=True)
    changed = (lead <= 192) & (change != 0)
    extend = changed & (change == 1)
    truth = np.eye(3)[changed.astype(int) + extend.astype(int)]
    gear = np.rint(r[:, [2, 5]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    base = np.c_[designs["pool"], r, ext["distance"], ext["current"]]
    first = np.c_[base, ext["move"][:, ::2]]
    speed = np.c_[first, motion["speed"]]
    features = dict(base=base, first=first, speed=speed)
    for key in ["toward", "reverse", "swap"]:
        features[key] = np.c_[speed, motion[key]]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekcost16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {k: {} for k in ["event", "side", "next", "winner"]}
        for name, z in features.items():
            pred = fit(z, y, None, s, masks=masks)
            p = fit(z, changed, None, s, masks=masks)
            q = fit(z, extend, None, s, masks=[(a & changed, b) for a, b in masks])
            prob = np.c_[1 - p, p * (1 - q), p * q]
            losses["winner"][name] = (pred - y) ** 2
            losses["next"][name] = ((prob - truth) ** 2).sum(1)
            losses["event"][name] = (p - changed) ** 2
            losses["side"][name] = (q - extend) ** 2
        for task, bank in losses.items():
            assert all(np.isfinite(v).all() for v in bank.values())
            for scope, keep in [("all", np.ones(len(s), bool)), ("matched", matched.copy())]:
                if task == "side":
                    keep &= changed
                if task in ["winner", "next"]:
                    refrow = old.query("split==@split and scope==@scope and task==@task and model=='first'").iloc[0]
                    np.testing.assert_allclose(
                        [bank["first"][keep].mean(), bank["base"][keep].mean()],
                        [refrow.brier, refrow.baseline],
                        atol=1e-7,
                    )
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                assert (denom > 0).all()
                for name, ref in [
                    ("first", "base"),
                    ("speed", "first"),
                    ("toward", "speed"),
                    ("toward", "reverse"),
                    ("toward", "swap"),
                ]:
                    delta = bank[name] - bank[ref]
                    boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=name,
                            ref=ref,
                            n=keep.sum(),
                            brier=bank[name][keep].mean(),
                            baseline=bank[ref][keep].mean(),
                            delta=delta[keep].mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' and scope=='all'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekdrift16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
