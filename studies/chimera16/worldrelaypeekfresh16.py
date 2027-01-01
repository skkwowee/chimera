"""Fresh and recurring estimated sight for immediate damage after opening death."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeekburst16 import OUT, choice, damage, history, inputs, inventory, models


def past(d, i, j, z):
    n = len(d)
    offsets = np.array([-32, -16, -8, 0])
    poses = np.empty((n, 4, 10, 15), np.float32)
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            ids = g.row.to_numpy()
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            poses[g.index] = f["x"][ids][:, [0, 1, 2, 4]]
    live = poses[:, -1, :, 5] > 0
    print(
        "missing pre",
        (poses[:, :3, :, 5] <= 0).sum((0, 2)),
        ((poses[:, :3, :, 5] <= 0) & live[:, None, :]).sum((0, 2)),
        flush=True,
    )
    missing = (poses[:, 2, :, 5] <= 0).all(1)
    assert missing.sum() == 1
    poses[missing, 2] = poses[missing, 1]
    assert ((poses[:, :3, :, 5] > 0) | ~live[:, None, :]).all()
    x = poses.reshape(-1, 10, 15)
    rows = d.iloc[np.repeat(np.arange(n), 4)].reset_index(drop=True)
    seconds = rows.age.to_numpy() + np.tile(offsets, n) / 64
    wall, smoke = rays(rows, x, seconds)
    access = (wall & ~smoke & (x[:, :, 14, None] < 0.1)).reshape(n, 4, 10, 10).transpose(0, 2, 3, 1)
    aim = np.exp(-degrees(x) / 20).reshape(n, 4, 10, 10).transpose(0, 2, 3, 1)
    r = np.arange(n)[:, None]
    for u, v, k in [(i, j, 7), (j, i, 8)]:
        np.testing.assert_array_equal(access[r, u, v, -1], z[:, :40, k])
        np.testing.assert_allclose(aim[r, u, v, -1], z[:, :40, k - 2], atol=1e-6)
    peer = rotate(poses[:, -1, :, 5] > 0)

    def design(mode):
        cols = []
        for u, v in [(i, j), (j, i)]:
            now = access[r, u, v, -1]
            if mode == "swap":
                u, v = peer[r, u], peer[r, v]
            a = access[r, u, v, :3]
            b = aim[r, u, v, :3]
            if mode == "reverse":
                a, b = a[:, :, ::-1], b[:, :, ::-1]
            if mode != "aim":
                cols.extend([a.mean(2), a[:, :, 2], now & ~a.any(2), ~now & a.any(2)])
            if mode != "line":
                cols.extend([b.mean(2), b[:, :, 2], (a * b).max(2)])
        extra = np.pad(np.stack(cols, axis=2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

    a = access[r, i, j]
    now = a[:, :, -1]
    before = a[:, :, :3]
    groups = dict(
        fresh=now & ~before.any(2),
        persistent=a.all(2),
        mixed=now & before.any(2) & ~before.all(2),
        lost=~now & before.any(2),
        blocked=~a.any(2),
    )
    assert np.all(sum(v.astype(int) for v in groups.values()) == 1)
    return dict(base=z, **{mode: design(mode) for mode in ["line", "aim", "full", "swap", "reverse"]}), groups


def run():
    d, _, s, teams, pair, _, features, i, j = inputs()
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    z = inventory(d, i, j, bank["own"])["full"]
    _, burst = history(d, i, j, z)
    designs, groups = past(d, i, j, burst["count"])
    y = damage(d, i, j)
    truth = np.eye(41)[y]
    actual = {key: (mask * truth[:, :40]).sum(1) for key, mask in groups.items()}
    print("hits", {k: v.sum() for k, v in actual.items()})
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekburst16_scores.csv")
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
        losses = {}
        for key, x in designs.items():
            pred = choice(x, y, np.ones(n), masks)
            joint = pred[:, :40]
            cond = joint / joint.sum(1, keepdims=True)
            loss = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
            for name, mask in groups.items():
                loss[name] = ((joint * mask).sum(1) - actual[name]) ** 2
            losses[key] = loss
        for task in losses["base"]:
            keep = y < 40 if task == "identity" else np.ones(n, bool)
            if task in ["joint", "identity"]:
                record = old.query("split==@split and task==@task and model=='count' and ref=='base'").iloc[0]
                np.testing.assert_allclose(losses["base"][task][keep].mean(), record.brier, atol=1e-7)
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for key, ref in [
                ("line", "base"),
                ("aim", "base"),
                ("full", "base"),
                ("full", "reverse"),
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
                        events=actual[task].sum() if task in actual else sum(y < 40),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(
        df.query("split=='series' and (task in ['joint','identity'] or (model=='full' and ref=='base'))").to_string(
            index=False
        )
    )
    df.to_csv(OUT / "worldrelaypeekfresh16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
