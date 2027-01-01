"""Audit blocked pairs and forecast sightline changes without future pose inputs."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekfresh16 import OUT, choice, damage, history, inputs, inventory, models, past, rays


def snapshots(d):
    poses = np.empty((len(d), 5, 10, 15), np.float32)
    left = np.empty(len(d))
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            ids = g.row.to_numpy()
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            poses[g.index] = f["x"][ids][:, [1, 4, 5, 6, 7]]
            left[g.index] = f["remaining"][ids]
    return poses, left


def forecast(d, i, j, z, poses):
    old, x = poses.transpose(1, 0, 2, 3)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    peer = rotate(x[:, :, 5] > 0)
    n = len(d)
    r = np.arange(n)[:, None]
    velocity = np.stack([v, -v, v[r, peer]], axis=1)
    future = np.repeat(x[:, None], 3, axis=1)
    future[:, :, :, :3] += velocity
    frame = d.iloc[np.repeat(np.arange(n), 3)].reset_index(drop=True)
    wall, smoke = rays(frame, future.reshape(-1, 10, 15), frame.age.to_numpy())
    line = (wall & ~smoke).reshape(n, 3, 10, 10) & (x[:, None, :, 14, None] < 0.1)
    result = dict(base=z)
    for a, key in enumerate(["forward", "reverse", "swap"]):
        cols = []
        for u, w, k in [(i, j, 7), (j, i, 8)]:
            projected = line[:, a][r, u, w]
            opened = projected & ~z[:, :40, k].astype(bool)
            cols.extend([opened, opened * z[:, :40, k - 2]])
        extra = np.pad(np.stack(cols, axis=2), ((0, 0), (0, 1), (0, 0)))
        result[key] = np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], axis=2)
    return result


def labels(d, i, j, y, blocked, poses, left):
    ids = np.flatnonzero((y < 40) & blocked[np.arange(len(y)), y.clip(max=39)])
    assert len(ids) == 202
    lead = []
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for l in ids:
        lo, hi = np.searchsorted(log[:, 0], [d.key.iloc[l], d.key.iloc[l] + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - d.tick.iloc[l]
        valid = (dt > 0) & (kind == 0) & (gun == 1) & (hp > 0) & (a == i[l, y[l]]) & (b == j[l, y[l]])
        lead.append(dt[valid].min())
    lead = np.array(lead)
    assert (lead <= 32).all()
    offsets = np.array([8, 16, 24])
    u, h = np.where(offsets[None, :] < lead[:, None])
    r = ids[u]
    a, b = i[r, y[r]], j[r, y[r]]
    x = poses[r, h]
    t = np.arange(len(x))
    keep = (left[r] > offsets[h]) & (x[t, a, 5] > 0) & (x[t, b, 5] > 0)
    frame = d.iloc[r[keep]].reset_index(drop=True)
    wall, smoke = rays(frame, x[keep], frame.age.to_numpy() + offsets[h[keep]] / 64)
    seen = wall & ~smoke & (x[keep, :, 14, None] < 0.1)
    access = seen[np.arange(len(frame)), a[keep], b[keep]]
    first = np.full(len(ids), 999)
    np.minimum.at(first, u[keep][access], offsets[h[keep]][access])
    print(
        "too soon, excluded frames, first at 8/16/24, sampled but unresolved",
        sum(lead <= 8),
        sum(~keep),
        [sum(first == v) for v in offsets],
        sum((first == 999) & (lead > 8)),
    )
    return np.where(np.isin(np.arange(len(y)), ids[first < 999]), y, 40)


def run():
    d, _, s, teams, pair, _, features, i, j = inputs()
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = burst["count"]
    _, groups = past(d, i, j, z)
    poses, left = snapshots(d)
    designs = forecast(d, i, j, z, poses[:, :2])
    hit = damage(d, i, j)
    opened = labels(d, i, j, hit, groups["blocked"], poses[:, 2:], left)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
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
        for label, y in [("all", hit), ("reveal", opened)]:
            truth = np.eye(41)[y]
            losses = {}
            for key, design in designs.items():
                prob = choice(design, y, np.ones(n), masks)
                losses[key] = dict(joint=((prob - truth) ** 2).sum(1), event=(prob[:, 40] - (y == 40)) ** 2)
            if label == "all":
                old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekburst16_scores.csv")
                np.testing.assert_allclose(
                    losses["base"]["joint"].mean(),
                    old.query("split==@split and task=='joint' and model=='count'").brier.iloc[0],
                    atol=1e-7,
                )
            for task, err in losses["forward"].items():
                for ref in ["base", "reverse", "swap"]:
                    delta = err - losses[ref][task]
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            label=label,
                            task=task,
                            ref=ref,
                            n=n,
                            events=sum(y < 40),
                            brier=err.mean(),
                            baseline=losses[ref][task].mean(),
                            delta=delta.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekreveal16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
