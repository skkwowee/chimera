"""Directed navigation proxies among living players at the Feed kill.
Use nearest area centers only with small projection errors."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitefeedraw16 import OUT
from crocoiteforknet16 import ROOT, development, labels, sample
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = ROOT / "crocoitebearingcache-routes-local.npz"


def main():
    d = development()[0]
    z = sample()
    s = labels(z, 256)["s"]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    direct = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    valid = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    route = direct.copy()
    ok = np.zeros_like(valid)
    rows = []
    for name, idx in d.iloc[z["r"][s]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        err, node = tree.query(x[idx, :, :3])
        r, i, j = np.where(valid[idx])
        source = node[r, i]
        dest = node[r, j]
        origin, lookup = np.unique(source, return_inverse=True)
        length = np.zeros(len(r))
        for start in range(0, len(origin), 256):
            m = (lookup >= start) & (lookup < start + 256)
            paths = dijkstra(adj, indices=origin[start : start + 256])
            length[m] = paths[lookup[m] - start, dest[m]]
        good = (err[r, i] < 180) & (err[r, j] < 180) & np.isfinite(length)
        ok[idx[r], i, j] = good
        old = direct[idx[r], i, j]
        route[idx[r], i, j] = np.where(good, np.maximum(length, old), old)
        rows.append(
            dict(
                map=name,
                n=len(idx),
                pairs=len(r),
                mapped=good.sum(),
                detour=((length > old + 300) & good).sum(),
                median_error=np.median(err[r, i]),
            )
        )
        print(name, len(idx), len(origin), flush=True)
    np.savez(FILE, s=s, direct=direct, route=route, ok=ok)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebearingcache.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
