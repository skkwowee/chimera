"""Local navigation heading at the half-second read.
Follow shortest-path successors toward both approximate site regions.
No future player positions enter the heading cache."""

import json
from pathlib import Path

import numpy as np
from crocoitemarblegrid16 import ROOT, ROUTE, development, graph, sample, sites
from scipy.sparse.csgraph import dijkstra

FILE = ROOT / "crocoitemarblepath-local.npz"


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1)


def main():
    d = development()[0]
    z = sample()
    with np.load(ROUTE) as f:
        s = f["s"]
        live = f["live"]
    x = z["x"][s, 8, :, :3]
    root = Path.home() / ".awpy"
    cfg = json.loads((root / "maps/map-data.json").read_text())
    direction = np.zeros((*x.shape[:2], 2, 4, 3), "f")
    for name, ids in d.iloc[z["r"][s]].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        pos = x[ids]
        err, node = tree.query(pos)
        for k, nodes in enumerate(sites(name, tree.data, cfg["de_" + name])):
            dist, pred, _ = dijkstra(adj.T, indices=nodes, min_only=True, return_predecessors=True)
            start = dist[node]
            ok = (err < 180) & np.isfinite(start)
            direction[ids, :, k, 3] = unit(tree.data[nodes].mean(0) - pos)
            cur = node.copy()
            for h, budget in enumerate((140, 360, 700)):
                for _ in range(45):
                    step = (pred[cur] >= 0) & ok & (dist[cur] > start - budget)
                    if not step.any():
                        break
                    cur[step] = pred[cur[step]]
                direction[ids, :, k, h] = unit(tree.data[cur] - pos) * (ok & (cur != node))[:, :, None]
    direction[~live] = 0
    assert np.isfinite(direction).all()
    print(np.linalg.norm(direction[live], axis=-1).mean((0, 1)))
    np.savez(FILE, s=s, direction=direction)


if __name__ == "__main__":
    main()
