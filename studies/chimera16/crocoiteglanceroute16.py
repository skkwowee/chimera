"""Matched route distances to sampled and counterfactual points."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitefeednet16 import development
from crocoiteglancehistory16 import FILE as HISTORY
from crocoiteglancehistory16 import OUT, ROOT, sample
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = ROOT / "crocoiteglanceroute-dist-local.npz"


def main():
    d = development()[0]
    z = sample()
    with np.load(HISTORY) as f:
        u = f["s"][f["q"]]
        x = np.stack([z["x"][u, 4, f["w"], :3], f["own_loc"], f["own_wrong"]], 1)
    direct = np.linalg.norm(x[:, 1:] - x[:, :1], axis=2)
    route = direct.copy()
    rows = []
    for name, idx in d.iloc[z["r"][u]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        err, node = tree.query(x[idx])
        origin, lookup = np.unique(node[:, 0], return_inverse=True)
        paths = dijkstra(adj, indices=origin)
        length = paths[lookup[:, None], node[:, 1:]]
        good = (err[:, :1] < 180) & (err[:, 1:] < 180) & np.isfinite(length)
        route[idx] = np.where(good, np.maximum(length, direct[idx]), direct[idx])
        rows.append(
            dict(map=name, n=len(idx), mapped=good[:, 0].sum(), detour=(route[idx, 0] > direct[idx, 0] + 300).sum())
        )
    np.savez(FILE, u=u, direct=direct, route=route)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglanceroute.csv", index=False)


if __name__ == "__main__":
    main()
