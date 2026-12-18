"""Trace T sight toward hypothetical CT positions along routes to the planted objective."""

import hashlib
import json
from pathlib import Path

import numpy as np
from competition16 import degrees
from history16 import DEST, OUT, development
from pairpaths16 import graph
from perception16 import frame
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def sample(tree, adj, xyz, goal):
    error, start = tree.query(xyz)
    miss, end = tree.query(goal)
    nodes, inv = np.unique(end, return_inverse=True)
    cost, pred = dijkstra(adj.T, indices=nodes, return_predecessors=True)
    inv = inv.ravel()
    length = cost[inv, start]
    trusted = (error < 180) & (miss < 180) & np.isfinite(length)
    steps = np.array([125, 250, 500])
    dist = np.linalg.norm(goal - xyz, axis=1)
    straight = xyz[:, None] + (goal - xyz)[:, None] * np.minimum(1, steps[None] / dist.clip(min=1)[:, None])[..., None]
    route = straight.copy()
    for k in np.flatnonzero(trusted):
        node = start[k]
        points = [xyz[k]]
        while node != end[k]:
            node = pred[inv[k], node]
            assert node >= 0 and len(points) <= tree.n
            points.append(tree.data[node])
        points = np.vstack([*points, goal[k]])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        route[k] = np.column_stack([np.interp(steps, cum, q) for q in points.T])
        length[k] = cum[-1]
    return np.stack([route, straight], 1), np.where(trusted, length, dist), trusted


def main():
    d, h, _, _ = development()
    clock = np.load(DEST / "clock_local.npy")
    ix = np.flatnonzero(h[:, -1, 0, 13] > 0)
    x = h[ix, -1]
    bomb = clock[ix, 1:]
    assert (bomb != 0).any(1).all()
    df = d.iloc[ix].reset_index(drop=True)
    live = x[:, 5:, 5] > 0
    points = np.zeros((len(ix), 5, 2, 3, 3), dtype="f")
    length = np.zeros_like(live, dtype="f")
    trusted = np.zeros_like(live)
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    rays = np.zeros((len(ix), 5, 5, 2, 3), bool)
    for name, idx in df.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        r, c = np.where(live[idx])
        r = idx[r]
        points[r, c], length[r, c], trusted[r, c] = sample(tree, adj, x[r, c + 5, :3], bomb[r])
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, a, c = np.where((x[idx, :5, 5, None] > 0) & live[idx, None])
        r = idx[r]
        eye = x[r, a, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, a, 11]
        for m in range(2):
            for s in range(3):
                torso = points[r, c, m, s].copy()
                torso[:, 2] += 45
                rays[r, a, c, m, s] = clear(scene, eye, torso)
        del mesh, scene, tri
    np.save(OUT / "approachpoints-local.npy", points)
    flash = np.load(OUT / "pastview-local.npz")["flash"][ix, -1, :5]
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[ix, -1, :, 2] > 0
    possible = np.zeros_like(rays)
    aim = np.zeros_like(rays, dtype="f")
    for m in range(2):
        for s in range(3):
            pose = x.copy()
            pose[:, 5:, :3] = points[:, :, m, s]
            pose[:, 5:, 11] = 0
            smoke = np.zeros((len(ix), 5, 5), bool)
            for (series, demo), rows in df.groupby(["series", "demo"]).indices.items():
                with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as table:
                    smoke[rows] = render(df.iloc[rows], pose[rows, None], table)[:, 0, :5, 5:]
            view = frame(pose, scope)[1][:, :5, 5:]
            possible[..., m, s] = rays[..., m, s] & view & ~smoke & (flash[..., None] <= 0)
            aim[..., m, s] = np.exp(-degrees(pose)[:, :5, 5:] / 10) * possible[..., m, s]
    assert not (possible & ~rays).any()
    print(len(ix), live.sum(), trusted.sum(), possible.sum((0, 1, 2)))
    np.savez(
        OUT / "approachray-local.npz", ix=ix, rays=rays, possible=possible, aim=aim, length=length, trusted=trusted
    )


if __name__ == "__main__":
    main()
