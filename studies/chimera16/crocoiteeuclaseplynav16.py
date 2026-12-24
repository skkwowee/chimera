"""Directed opposing pair distances on the Weave grid, with explicit projection fallback."""

import hashlib
import json
from pathlib import Path

import numpy as np
from crocoiteeuclaseplywall16 import data, read, store, weave
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def main():
    _, d, *_ = data()
    h = read("data", weave)
    i, u, v = h["i"], h["u"], h["v"]
    pos = h["x"][:, [0, -1], :, 2:5].astype(float)
    direct = np.linalg.norm(pos[i, :, u] - pos[i, :, v], axis=-1)
    ref = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    route = direct.copy()
    valid = np.zeros_like(direct, bool)
    for name, ix in d.iloc[h["r"]].groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
        tree, adj = graph(path)
        err, node = tree.query(pos[ix])
        j = np.flatnonzero(np.isin(i, ix))
        row = np.searchsorted(ix, i[j])
        source = node[row, :, u[j]]
        dest = node[row, :, v[j]]
        origin, lookup = np.unique(source.ravel(), return_inverse=True)
        lookup = lookup.reshape(source.shape)
        length = np.zeros_like(source, float)
        for start in range(0, len(origin), 256):
            m = (lookup >= start) & (lookup < start + 256)
            paths = dijkstra(adj, indices=origin[start : start + 256])
            length[m] = paths[lookup[m] - start, dest[m]]
        good = (err[row, :, u[j]] < 180) & (err[row, :, v[j]] < 180) & np.isfinite(length)
        valid[j] = good
        route[j] = np.where(good, np.maximum(length, direct[j]), direct[j])
        print(name, len(j), good[:, -1].sum(), sum(route[j, -1] > direct[j, -1] + 300), flush=True)
    assert (route >= direct).all()
    np.savez(store("nav"), route=route, direct=direct, valid=valid)


if __name__ == "__main__":
    main()
