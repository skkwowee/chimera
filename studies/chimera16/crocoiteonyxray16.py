"""Directed support for fixed lanes in front of opening survivors.
Later ray casts define labels only."""

from pathlib import Path

import numpy as np
from crocoitebreakray16 import TriangleMesh, clear, clouds, eye, rtcore_scene
from crocoitemarblegrid16 import FILE as GRID
from crocoitemarblegrid16 import OUT, ROOT, development, graph, sample
from crocoiteonsetrays16 import obscured
from crocoitepreaimphys16 import forward

FILE = ROOT / "crocoiteonyxray-local.npz"


def cosine(x, end):
    delta = end - eye(x)
    return (forward(x[:, 3:5]) * delta).sum(-1) / np.linalg.norm(delta, axis=-1).clip(1)


def anchors(scene, tree, x, fog, r):
    angles = np.arange(16) * np.pi / 8
    rays = np.c_[np.cos(angles), np.sin(angles), angles * 0]
    test = x[:, None, None, :3] + rays[:, None] * np.array([300, 600, 900])[:, None]
    error, idx = tree.query(test.reshape(len(x), -1, 3))
    point = tree.data[idx].copy()
    point[:, :, 2] += 55
    start = eye(x)[:, None, :]
    gap = np.linalg.norm(point - start, axis=2)
    valid = (error < 170) & (gap >= 200)
    i, j = np.where(valid)
    a, b = start[i, 0], point[i, j]
    valid[i, j] = clear(scene, a, b) & ~obscured(fog, r[i], a, b)
    dot = (forward(x[:, 3:5])[:, None] * (point - start)).sum(2) / gap.clip(1)
    merit = np.where(valid, dot - 0.00008 * abs(gap - 550), -10)
    best = merit.argmax(1)
    return point[np.arange(len(x)), best], merit.max(1) > 0.65


def main():
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(OUT / "exactgrid-local.npz") as e:
        s = b["s"]
        live = b["live"]
        j = np.zeros(len(d), int)
        j[e["r"]] = np.arange(len(e["r"]))
        ix = j[z["r"][s]]
        x = e["x"][ix]
        np.testing.assert_array_equal(e["tick"][ix], z["t"][s])
        np.testing.assert_allclose(x[:, 9], z["x"][s, 8])
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    sec = (z["t"][s] - z["start"][s]) / 64
    fog = [clouds(meta.assign(seconds=sec + h)) for h in (0.5, 2, 3, 5)]
    lane = np.zeros((len(s), 10, 3))
    valid = np.zeros_like(live)
    line = np.zeros((len(s), 4, 10, 10), bool)
    wall = np.zeros_like(line)
    angle = np.zeros_like(line, float)
    blind = np.zeros_like(line)
    active = np.zeros_like(line)
    for name, ids in meta.groupby("map").indices.items():
        root = Path.home() / ".awpy"
        tree, _ = graph(root / "navs" / f"de_{name}.json")
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, w = np.where(live[ids])
        r = ids[q]
        lane[r, w], valid[r, w] = anchors(scene, tree, x[r, 9, w], fog[0], r)
        q, w, u = np.where(valid[ids, :, None] & live[ids, None, :])
        r = ids[q]
        dst = lane[r, w]
        for k, h in enumerate((9, 11, 12, 13)):
            src = x[r, h, u]
            ok = src[:, 5] > 0
            first = eye(src)
            vis = clear(scene, first, dst) & ok
            line[r, k, w, u] = vis & ~obscured(fog[k], r, first, dst)
            wall[r, k, w, u] = vis
            angle[r, k, w, u] = cosine(src, dst)
            blind[r, k, w, u] = src[:, 14] > 0
            active[r, k, w, u] = ok
        del mesh, scene, tri
        print(name, valid[ids].sum(), flush=True)
    assert line[:, 0].diagonal(axis1=1, axis2=2)[valid].all()
    print(valid.sum(), live.sum())
    np.savez(
        FILE, s=s, live=live, lane=lane, valid=valid, line=line, wall=wall, angle=angle, blind=blind, active=active
    )


if __name__ == "__main__":
    main()
