"""Test live ally capsule overlap on map-clear rays at opening and shared access."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from bodyblock16 import overlap
from sight16 import TriangleMesh, clear, rtcore_scene
from worldrelaypeekpressure16 import OUT, clocks, inputs, labels, logistic, outcomes


def obstruction(frame, x, a, b):
    r = np.arange(len(a))
    start = x[r, a, :3].copy()
    start[:, 2] += 64 - 18 * x[r, a, 11]
    torso = x[r, b, :3].copy()
    torso[:, 2] += 45 - 14 * x[r, b, 11]
    head = x[r, b, :3].copy()
    head[:, 2] += 64 - 18 * x[r, b, 11]
    rays = np.zeros((len(a), 2), bool)
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, p in enumerate([torso, head]):
            rays[ix, k] = clear(scene, start[ix], p[ix])
        del mesh, scene, tri
    slots = np.arange(10)
    u, c = np.where((x[:, :, 5] > 0) & (slots != a[:, None]) & (slots // 5 == a[:, None] // 5) & rays.any(1)[:, None])
    result = {}
    for radius in [12, 16]:
        blocked = np.zeros((len(a), 2, 2), bool)
        for k, p in enumerate([torso, head]):
            mask = overlap(start[u], p[u], x[u, c, :3], 72 - 18 * x[u, c, 11], radius)
            np.logical_or.at(blocked[:, k], u, mask)
        for k in [0, 1]:
            front = blocked[:, :, k] & rays
            result[radius, k] = np.stack([front.any(1), front.any(1) & ~(rays & ~front).any(1)], 1)
    return rays, result


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    stamp, l, h = labels(d, i, j)
    x, ready, _ = clocks(d, i, j)
    shared, clean, when, _ = outcomes(d, i, j, l, h, ready, stamp)
    u, v = np.where(shared)
    frame = d.iloc[u].reset_index(drop=True)
    current = np.empty_like(x[u])
    for (series, demo), g in frame.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            current[g.index] = f["x"][g.row.to_numpy(), 4 + when[u[g.index], v[g.index]] // 8]
    edges = np.stack([l[u, v], h[u, v]], 1)
    row = np.repeat(np.arange(len(d)), 40)
    ids = np.r_[row, np.repeat(u, 2)]
    poses = np.concatenate([x[row], np.repeat(current, 2, axis=0)])
    idx = np.r_[np.tile(np.arange(40), len(d)), edges.ravel()]
    rays, flags = obstruction(d.iloc[ids].reset_index(drop=True), poses, i[ids, idx], j[ids, idx])
    n = len(row)
    assert rays[n:].any(1).all()
    counts = []
    for radius in [12, 16]:
        f = flags[radius, 0][n:].reshape(-1, 2, 2).any(1)
        for name, mask in [("none", ~f[:, 0]), ("partial", f[:, 0] & ~f[:, 1]), ("all_clear_rays", f[:, 1])]:
            counts.append(
                dict(
                    radius=radius,
                    group=name,
                    n=mask.sum(),
                    rounds=len(np.unique(u[mask])),
                    surviving_finish=clean[u, v][mask].sum(),
                )
            )
    print(pd.DataFrame(counts).to_string(index=False))
    pd.DataFrame(counts).to_csv(OUT / "worldrelaypeekpressurebody16_counts.csv", index=False)
    z = features["access"][:, :40]
    y = stamp <= 64

    def design(k):
        extra = flags[16, k][:n].reshape(len(d), 40, 2)
        return np.concatenate([z, extra, extra * z[:, :, 5, None]], 2)

    designs = dict(base=z, front=design(0), behind=design(1))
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
            loss = np.where(y, -np.log(p), -np.log1p(-p))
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
                    median_ms=np.median(stamp[top, pick][ok]) * 1000 / 64,
                )
            )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekpressurebody16_scores.csv", index=False)


if __name__ == "__main__":
    main()
