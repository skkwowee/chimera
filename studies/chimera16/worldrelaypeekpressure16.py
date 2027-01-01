"""At opening death forecast sampled shared access and a subsequent surviving finish."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaypeekjointfocus16 import OUT, inputs, labels, logistic


def clocks(d, i, j):
    n = len(d)
    poses = np.empty((n, 5, 10, 15), np.float32)
    ticks = np.arange(0, 33, 8)
    remaining = np.zeros(n)
    for (series, demo), g in d.groupby(["series", "demo"]):
        ids = g.row.to_numpy()
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            poses[g.index] = f["x"][ids, 4:9]
            remaining[g.index] = f["remaining"][ids]
    frame = d.iloc[np.repeat(np.arange(n), 5)].reset_index(drop=True)
    x = poses.reshape(-1, 10, 15)
    wall, smoke = rays(frame, x, frame.age.to_numpy() + np.tile(ticks, n) / 64)
    open_ray = wall & ~smoke & (x[:, :, 14, None] < 0.1) & (degrees(x) < 30)
    ready = open_ray.reshape(n, 5, 10, 10).transpose(0, 2, 3, 1)[np.arange(n)[:, None], i, j]
    return poses[:, 0], ready & (remaining[:, None, None] >= ticks), remaining


def outcomes(d, i, j, l, h, ready, stamp):
    r = np.arange(len(d))[:, None]
    a, b, t = i[r, l], i[r, h], j[r, l]
    shared = ready[r, l] & ready[r, h]
    when = np.where(shared[:, :, 1:], np.arange(8, 33, 8), 999).min(2)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    death = np.full((len(d), 10), 999)
    kill = np.full((len(d), 10, 10), 999)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, time, actor, v, gun, kind, _ = log[lo:hi].T
        dt = time - row.tick
        dead = (kind == 1) & (v >= 0) & (v < 10) & (dt > 0) & (dt <= 64)
        np.minimum.at(death[u], v[dead], dt[dead])
        valid = dead & (gun == 1) & (actor >= 0) & (actor < 10)
        np.minimum.at(kill[u], (actor[valid], v[valid]), dt[valid])
    finish = np.minimum(kill[r, a, t], kill[r, b, t])
    survive = np.minimum(death[r, a], death[r, b]) > 64
    overlap = when <= 32
    won = overlap & (finish > when) & (finish <= 64)
    both = np.maximum(stamp[r, l], stamp[r, h]) <= 64
    assert (np.minimum(stamp[r, l], stamp[r, h])[won] <= finish[won]).all()
    rows = []
    for name, mask in [("all", overlap), ("already", overlap & shared[:, :, 0]), ("new", overlap & ~shared[:, :, 0])]:
        rows.append(
            dict(
                group=name,
                n=mask.sum(),
                rounds=mask.any(1).sum(),
                finish=(mask & won).sum(),
                surviving_finish=(mask & won & survive).sum(),
                both_damage=(mask & both).sum(),
                surviving_both_damage=(mask & won & survive & both).sum(),
            )
        )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekpressure16_counts.csv", index=False)
    return overlap, won & survive, when, finish


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    stamp, l, h = labels(d, i, j)
    x, ready, remaining = clocks(d, i, j)
    overlap, clean, when, finish = outcomes(d, i, j, l, h, ready, stamp)
    print("rounds ending before 64", sum(remaining < 64))
    r = np.arange(len(d))[:, None]
    z = features["access"][:, :40]
    a, b = z[r, l], z[r, h]
    base = np.concatenate([(a + b) / 2, abs(a - b)[:, :, [4, 5, 6, 7, 8, 9, 10, 17, 18]]], 2)

    def unit(p):
        return p / np.maximum(np.linalg.norm(p, axis=2, keepdims=True), 1e-6)

    p = x[r, i[r, l], :2] - x[r, j[r, l], :2]
    q = x[r, i[r, h], :2] - x[r, j[r, h], :2]
    spread = 1 - (unit(p) * unit(q)).sum(2)
    extra = np.stack(
        [spread, spread * np.minimum(a[:, :, 5], b[:, :, 5]), np.exp(-np.linalg.norm(p - q, axis=2) / 400)], 2
    )
    geo = np.concatenate([base, extra], 2)
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    results = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        for task, y, time in [("overlap", overlap, when), ("surviving_finish", clean, finish)]:
            if y.sum() < 15:
                continue
            for key, design in [("base", base), ("geometry", geo)]:
                pred = logistic(design, y, masks)
                loss = np.where(y, -np.log(pred), -np.log1p(-pred))
                if key == "base":
                    ref = loss
                delta = (loss - ref).mean(1)
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                u = np.argsort(-pred.max(1))[:50]
                v = pred[u].argmax(1)
                ok = y[u, v]
                results.append(
                    dict(
                        split=name,
                        task=task,
                        model=key,
                        events=y.sum(),
                        rounds=y.any(1).sum(),
                        expected=pred.sum(),
                        brier=np.mean((pred - y) ** 2),
                        logloss=loss.mean(),
                        delta=delta.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                        correct=ok.sum(),
                        false=50 - ok.sum(),
                        mean_prob=pred[u, v].mean(),
                        coverage=ok.sum() / y.any(1).sum(),
                        median_ms=np.median(time[u, v][ok]) * 1000 / 64 if ok.any() else np.nan,
                    )
                )
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekpressure16_scores.csv", index=False)


if __name__ == "__main__":
    main()
