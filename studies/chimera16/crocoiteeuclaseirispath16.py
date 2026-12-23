"""Development distances to last observed dropper at each separate forecast time."""

from pathlib import Path

import numpy as np
from crocoiteeuclasegaleground16 import DROP, OUT, ground, load
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = OUT / "crocoiteeuclaseirispath-local.npz"


def main():
    b, z, d, _ = load()
    active, _ = ground(b, z)
    s = b["s"][active]
    with np.load(DROP) as f:
        point = f["pos"][active]
        age = f["age"][active]
    xyz = z["x"][s, :, :, :3].astype(float)
    live = z["x"][s, :, :, 5] > 0
    assert np.all(live[:, 1] | ~live[:, 4])
    line = np.linalg.norm(xyz - point[:, None, None], axis=3)
    route = line.copy()
    toward = point[:, None, None] - xyz
    trusted = np.zeros_like(line, bool)
    for name, ix in d.iloc[z["r"][s]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        err, loc = tree.query(xyz[ix])
        miss, target = tree.query(point[ix])
        unique, row = np.unique(target, return_inverse=True)
        dist, pred = dijkstra(adj.T, indices=unique, return_predecessors=True)
        a = dist[row[:, None, None], loc]
        ok = live[ix] & (err < 180) & (miss[:, None, None] < 180) & np.isfinite(a)
        route[ix] = np.where(ok, np.maximum(line[ix], a), line[ix])
        nxt = pred[row[:, None, None], loc]
        direction = tree.data[nxt.clip(0)] - xyz[ix]
        toward[ix] = np.where((ok & (nxt >= 0) & (a > line[ix] + 40))[:, :, :, None], direction, toward[ix])
        trusted[ix] = ok
    np.savez(FILE, s=s, age=age, point=point, live=live, line=line, route=route, toward=toward, trusted=trusted)
    print(len(s), trusted[:, 4].sum(), live[:, 4].sum())


if __name__ == "__main__":
    main()
