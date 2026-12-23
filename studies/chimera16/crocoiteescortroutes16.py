"""Directed approximate route length to the recorded release origin.
No pickup coordinates or pickup time are used in this cache."""

from pathlib import Path

import numpy as np
from crocoitepursebag16 import FILE as BAG
from crocoitepursebag16 import ROOT, development, sample
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = ROOT / "crocoiteescortroutes-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(BAG) as f:
        drop = f["drop"]
        q = np.flatnonzero(drop[:, 0] > 0)
        u = f["s"][q]
    point = drop[q, 4:7]
    pos = z["x"][u, :5, :, :3]
    live = z["x"][u, 4, :, 5] > 0
    direct = np.linalg.norm(pos - point[:, None, None], axis=3)
    route = direct.copy()
    ok = np.zeros_like(direct, bool)
    for name, j in d.iloc[z["r"][u]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        err, node = tree.query(pos[j])
        e, target = tree.query(point[j])
        unique, rev = np.unique(target, return_inverse=True)
        path = dijkstra(adj.T, indices=unique)
        distance = path[rev[:, None, None], node]
        valid = (e[:, None, None] < 180) & (err < 180) & np.isfinite(distance) & live[j, None, :]
        route[j] = np.where(valid, np.maximum(distance, direct[j]), direct[j])
        ok[j] = valid
    print(len(q), live.sum(), ok[:, 4].sum())
    np.savez(FILE, q=q, u=u, point=point, route=route, direct=direct, ok=ok)


if __name__ == "__main__":
    main()
