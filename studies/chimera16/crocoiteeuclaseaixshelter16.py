"""Predict breaking an incoming static sightline from as-of exposure and velocity."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrescue16 import OUT, compare, fit, folds, main, rounds, store
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def rays(d, r, origin, poses):
    result = np.zeros(poses.shape[:2], bool)
    for name, h in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for t in range(poses.shape[1]):
            x = poses[h, t]
            head = x[:, 2:5].copy()
            head[:, 2] += 64 - 18 * x[:, 7]
            torso = x[:, 2:5].copy()
            torso[:, 2] += 45 - 14 * x[:, 7]
            result[h, t] = clear(scene, origin[h], head) | clear(scene, origin[h], torso)
        del mesh, scene, tri
    return result


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r = a["r"][i]
    tick = a["tick"][i]
    delay = a["lost"][i, j]
    x = a["pose"][i]
    rows = np.arange(len(i))
    opp = live & (np.arange(10) // 5 != j[:, None] // 5)
    gap = np.linalg.norm(x[:, -1, :, 2:5] - x[rows, -1, j, None, 2:5], axis=2)
    with np.load(store("ray")) as ray:
        history = np.stack(
            [
                (ray["wall" + k][i].transpose(0, 2, 1)[rows, j] & ~ray["smoke" + k][i].transpose(0, 2, 1)[rows, j])
                for k in ("32", "16", "8", "0")
            ],
            1,
        )
    seen = history[:, -1] & opp
    h = np.flatnonzero(seen.any(1))
    v = np.argmin(np.where(seen, gap, np.inf), axis=1)[h]
    origin = x[h, -1, v, 2:5].copy()
    origin[:, 2] += 64 - 18 * x[h, -1, v, 7]
    pose = x[h, :, j[h]]
    past = history[h, :, v]
    times = np.arange(0, 65, 8)
    future = np.zeros((len(h), len(times), 8), "f")
    for rid, start, _, frames, _ in rounds(d):
        idx = np.flatnonzero(r[h] == rid)
        t = tick[h[idx], None] - start + times
        row, col = np.where(t < len(frames))
        future[idx[row], col] = frames[t[row, col], j[h[idx[row]]], :8]
    np.testing.assert_allclose(future[:, 0], pose[:, -1], atol=1e-4)
    projected = np.repeat(pose[:, 3:4], 4, axis=1)
    velocity = pose[:, 3, 2:5] - pose[:, 2, 2:5]
    projected[:, :, 2:5] += velocity[:, None] * np.array([1, 2, -1, -2])[None, :, None]
    lines = rays(d, r[h], origin, np.concatenate([future, projected], axis=1))
    assert lines[:, 0].all()
    blocked = ~lines[:, : len(times)] & (future[:, :, 0] > 0) & (times < delay[h, None])
    held = blocked[:, 1:] & blocked[:, :-1]
    cover = held.any(1)
    forward = ~lines[:, -4:-2]
    reverse = ~lines[:, -2:]
    base = np.c_[motion[h], pooled[h], np.exp(-gap[h, v] / 800), seen[h].sum(1), np.linalg.norm(velocity, axis=1) / 32]
    hist = np.c_[base, past[:, :3]]
    models = dict(
        base=base,
        history=hist,
        duration=np.c_[base, past[:, :3].sum(1)],
        latest=np.c_[base, past[:, 2]],
        forward=np.c_[hist, forward],
        reverse=np.c_[hist, reverse],
    )
    outcomes = dict(early=held[:, :4].any(1), cover=cover, death=delay[h] <= 128)
    print("early", outcomes["early"].sum(), "median confirmed tick", np.median(times[1:][held[cover].argmax(1)]))
    print("reads fresh cover deaths", len(h), sum(~past[:, 2]), sum(cover), sum(delay[h] <= 128))
    index = dict(zip(n["r"], src, strict=True))
    report = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r[h]])):
        assert not tr[te, np.arange(len(h))].any()
        w = tr.astype("f") / np.bincount(r[h])[r[h]].astype("f")
        vals = {
            tag: np.stack([(fit(design, y, w, te) - y) ** 2 for y in outcomes.values()], 1)
            for tag, design in models.items()
        }
        for scope, take in dict(all=h >= 0, fresh=~past[:, 2], persistent=past[:, 2]).items():
            if k == "strict_":
                print(scope, take.sum(), cover[take].sum(), (delay[h][take] <= 128).sum())
            compare(
                report,
                d,
                r[h],
                take,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("history", "base"),
                    ("history", "duration"),
                    ("history", "latest"),
                    ("forward", "history"),
                    ("forward", "reverse"),
                ],
                list(outcomes),
            )
    pd.DataFrame(report).to_csv(OUT / "crocoiteeuclaseaixshelter.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
