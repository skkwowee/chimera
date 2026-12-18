"""Reflect only lateral movement, requiring both extrapolations to avoid static obstacles."""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -2:]
    x = h[:, -1]
    live = x[..., 5] > 0
    side = np.arange(10) // 5
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1].any(3)
    theta = degrees(x)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    prior = np.load(OUT / "projectray-local.npy", mmap_mode="r")
    tables = []
    for name, ix in dev.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, a, b = np.where(blocked[ix] & live[ix, :, None] & live[ix, None, :] & (side[:, None] != side))
        r = ix[r]
        axis = x[r, b, :3] - x[r, a, :3]
        axis[:, 2] = 0
        axis /= np.linalg.norm(axis, axis=1, keepdims=True).clip(min=1)
        paths = []
        available = np.ones(len(r), bool)
        for player in (a, b):
            pos = x[r, player, :3]
            v = pos - h[r, 0, player, :3]
            v[:, 2] = 0
            v *= np.minimum(1, 125 / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1))
            mirror = 2 * (axis * v).sum(1, keepdims=True) * axis - v
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), np.linalg.norm(mirror, axis=1), atol=0.001)
            for height, drop in ((64, 18), (45, 14)):
                start = pos.copy()
                start[:, 2] += height - drop * x[r, player, 11]
                pair = []
                for step in (v, mirror):
                    moved = np.linalg.norm(step, axis=1) > 0
                    available[moved] &= clear(scene, start[moved], (start + step)[moved])
                    pair.append(start + step)
                paths.append(pair)
        forward, reverse = [clear(scene, paths[0][j], paths[3][j]) for j in range(2)]
        np.testing.assert_array_equal(forward[available], prior[r, a, b, 0, 1][available])
        u = available & (forward != reverse)
        tables.append(
            pd.DataFrame(
                dict(
                    series=dev.series.to_numpy()[r[u]],
                    forward=forward[u],
                    angle=theta[r[u], a[u], b[u]],
                    tick=gun[r[u], a[u], b[u], 0],
                )
            )
        )
        del mesh, scene, tri
    table = pd.concat(tables)
    rows = []
    for angle in (5, 15, 180):
        for flag, g in table[table.angle <= angle].groupby("forward"):
            early = (g.tick > 0) & (g.tick <= 64)
            late = (g.tick > 64) & (g.tick <= 192)
            rows.append(
                dict(
                    max_error=angle,
                    forward=flag,
                    pairs=len(g),
                    series=g.series.nunique(),
                    mean_error=g.angle.mean(),
                    early=early.sum(),
                    late=late.sum(),
                    early_rate=early.mean(),
                    late_rate=late.mean(),
                )
            )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "lateral.csv", index=False)


if __name__ == "__main__":
    main()
