"""Replay newly shared angles and forecast them from opening motion."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeekpressure16 import OUT, clocks, inputs, labels, logistic, outcomes


def audit(d, x, u, a, b, t, tick, clean):
    frame = d.iloc[u].reset_index(drop=True)
    current = np.empty_like(x[u])
    for (series, demo), g in frame.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            current[g.index] = f["x"][g.row.to_numpy(), 4 + tick[g.index] // 8]
    ids = np.arange(len(u))[:, None]
    allies = np.stack([a, b], 1)
    variants = []
    for name in ["actual", "positions", "pose", "target", "all"]:
        v = current.copy()
        if name in ["positions", "pose", "all"]:
            v[ids, allies, :3] = x[u[:, None], allies, :3]
        if name in ["pose", "all"]:
            v[ids, allies, 3:5] = x[u[:, None], allies, 3:5]
            v[ids, allies, 11] = x[u[:, None], allies, 11]
        if name in ["target", "all"]:
            v[ids[:, 0], t, :3] = x[u, t, :3]
            v[ids[:, 0], t, 11] = x[u, t, 11]
        variants.append(v)
    poses = np.concatenate(variants)
    repeated = frame.iloc[np.tile(np.arange(len(u)), len(variants))].reset_index(drop=True)
    wall, smoke = rays(repeated, poses, repeated.age.to_numpy() + np.tile(tick, len(variants)) / 64)
    ready = wall & ~smoke & (poses[:, :, 14, None] < 0.1) & (degrees(poses) < 30)
    flags = ready.reshape(len(variants), len(u), 10, 10)[:, ids, allies, t[:, None]]
    assert flags[0].all()
    rows = []
    for name, f in zip(["actual", "positions", "pose", "target", "all"], flags, strict=True):
        for lost in range(3):
            mask = (~f).sum(1) == lost
            rows.append(
                dict(
                    frozen=name,
                    failed_rays=lost,
                    n=mask.sum(),
                    rounds=len(np.unique(u[mask])),
                    surviving_finish=sum(clean & mask),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekpressurefreeze16_counts.csv", index=False)


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    stamp, l, h = labels(d, i, j)
    x, ready, _ = clocks(d, i, j)
    overlap, clean, when, _ = outcomes(d, i, j, l, h, ready, stamp)
    r = np.arange(len(d))[:, None]
    y = overlap & ~(ready[r, l, 0] & ready[r, h, 0])
    u, v = np.where(y)
    assert len(u) == 124 and clean[u, v].sum() == 27
    audit(d, x, u, i[u, l[u, v]], i[u, h[u, v]], j[u, l[u, v]], when[u, v], clean[u, v])
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all() and f["offsets"][4] == -8
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        prev = f["x"][idx, 4]
    live = x[:, :, 5] > 0
    missing = live & (prev[:, :, 5] <= 0)
    print("missing prior live slots", missing.sum())
    prev[missing] = x[missing]
    peer = rotate(live)
    z = features["access"][:, :40]
    a, b = z[r, l], z[r, h]
    base = np.concatenate([(a + b) / 2, abs(a - b)[:, :, [4, 5, 6, 7, 8, 9, 10, 17, 18]]], 2)
    move = x[:, :, :3] - prev[:, :, :3]

    def design(delta):
        future = x.copy()
        future[:, :, :3] += delta * 2
        proj = np.exp(-degrees(future)[r, i, j] / 20)
        speed = np.linalg.norm(delta, axis=2) / 30
        extra = np.stack(
            [
                np.minimum(proj[r, l], proj[r, h]),
                np.maximum(proj[r, l], proj[r, h]),
                speed[r, j[r, l]],
                np.minimum(speed[r, i[r, l]], speed[r, i[r, h]]),
                np.maximum(speed[r, i[r, l]], speed[r, i[r, h]]),
            ],
            2,
        )
        return np.concatenate([base, extra], 2)

    designs = dict(base=base, motion=design(move), swap=design(move[r, peer]))
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for key, design in designs.items():
            p = logistic(design, y, masks)
            p[ready[r, l, 0] & ready[r, h, 0]] = 0
            loss = np.where(y, -np.log(p.clip(min=1e-15)), -np.log1p(-p))
            if key == "base":
                ref = loss
            delta = (loss - ref).mean(1)
            boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            top = np.argsort(-p.max(1))[:50]
            pick = p[top].argmax(1)
            ok = y[top, pick]
            rows.append(
                dict(
                    split=name,
                    model=key,
                    brier=np.mean((p - y) ** 2),
                    logloss=loss.mean(),
                    delta=delta.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    correct=ok.sum(),
                    false=50 - ok.sum(),
                    mean_prob=p[top, pick].mean(),
                    coverage=ok.sum() / y.any(1).sum(),
                    median_ms=np.median(when[top, pick][ok]) * 1000 / 64 if ok.any() else np.nan,
                )
            )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekpressurefreeze16_scores.csv", index=False)


if __name__ == "__main__":
    main()
