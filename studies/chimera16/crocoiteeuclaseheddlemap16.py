"""Map-only possible approach locations. No attacker pose in anchor selection or static rays."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseheddlefield16 import read, store, weft
from crocoiteeuclaseweftrace16 import data
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene


def anchors(d, r, bomb):
    out = np.zeros((len(r), 12, 3))
    keep = np.zeros((len(r), 12), bool)
    error = np.zeros(len(r))
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        gap, node = tree.query(bomb[ix])
        error[ix] = gap
        for h, n in zip(ix, node, strict=True):
            if error[h] >= 180:
                continue
            dist = dijkstra(adj.T, indices=n, limit=900)
            valid = np.flatnonzero((dist >= 300) & (dist <= 900))
            delta = tree.data[valid] - bomb[h]
            sector = (np.arctan2(delta[:, 1], delta[:, 0]) * 6 / np.pi + 12).astype(int) % 12
            for s in np.unique(sector):
                ids = valid[sector == s]
                k = ids[np.argmin(abs(dist[ids] - 600))]
                out[h, s] = tree.data[k]
                keep[h, s] = True
    return out, keep, error


def paths(d, r, points, keep, eye, dest):
    line = np.zeros((len(r), 5, 12), bool)
    danger = np.zeros((len(r), 12), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(keep[ix])
        if len(a):
            h = ix[a]
            other = points[h, b] + [0, 0, 64]
            danger[h, b] = clear(scene, other, dest[h]) | clear(scene, other, dest[h] + [0, 0, 19])
            for j in range(5):
                src = eye[h, j]
                line[h, j, b] = clear(scene, src, other) | clear(scene, src, other - [0, 0, 19])
        del mesh, scene, tri
    return line, danger


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", weft)
    z = read("field", store)
    ix = z["ix"]
    r = o["r"][ix]
    dest = o["x"][ix, 32, o["j"][ix], 2:5].copy()
    dest[:, 2] += 45 - 14 * o["x"][ix, 32, o["j"][ix], 7]
    points, keep, error = anchors(d, r, o["bomb"][ix])
    line, danger = paths(d, r, points, keep, z["eye"], dest)
    print(
        "snap",
        error.max(),
        "sectors",
        keep.sum(),
        "danger",
        danger.sum(),
        "any",
        danger.any(1).sum(),
        "support",
        (line & danger[:, None] & z["off"][:, :, None]).any((1, 2)).sum(),
    )
    np.savez(store("map"), points=points, keep=keep, error=error, line=line, danger=danger)


if __name__ == "__main__":
    main()
