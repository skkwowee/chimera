"""Where would an approach from v to u pass at three distances from u along the directed graph?"""

from pathlib import Path

import numpy as np
from crocoiteeuclaseplywall16 import data, read, store, weave
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def main():
    _, d, *_ = data()
    h = read("data", weave)
    nav = read("nav", store)
    i, u, v = h["i"], h["u"], h["v"]
    key = i * 100 + u * 10 + v
    rev = np.searchsorted(key, i * 100 + v * 10 + u)
    np.testing.assert_array_equal(key[rev], i * 100 + v * 10 + u)
    xyz = h["x"][:, -1, :, 2:5].astype(float)
    goals = np.repeat(xyz[i, v][:, None], 3, axis=1)
    valid = nav["valid"][rev, -1]
    for name, ix in d.iloc[h["r"]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        node = tree.query(xyz[ix])[1]
        j = np.flatnonzero(np.isin(i, ix) & valid)
        row = np.searchsorted(ix, i[j])
        origin, lookup = np.unique(node[row, v[j]], return_inverse=True)
        dest = node[row, u[j]]
        for start in range(0, len(origin), 256):
            loc = np.flatnonzero((lookup >= start) & (lookup < start + 256))
            length, pred = dijkstra(adj, indices=origin[start : start + 256], return_predecessors=True)
            r = lookup[loc] - start
            end = dest[loc]
            distance = length[r, end]
            np.testing.assert_allclose(np.maximum(distance, nav["direct"][j[loc], -1]), nav["route"][rev[j[loc]], -1])
            cur = end.copy()
            for n, goal in enumerate([200.0, 400.0, 800.0]):
                cur = end.copy()
                need = distance - goal
                active = need > 0
                for _ in range(256):
                    ids = np.flatnonzero(active & (length[r, cur] > need))
                    if not len(ids):
                        break
                    prev = cur[ids].copy()
                    nxt = pred[r[ids], prev]
                    assert (nxt >= 0).all()
                    cur[ids] = nxt
                    good = length[r[ids], nxt] <= need[ids]
                    pick = ids[good]
                    a, b = prev[good], nxt[good]
                    scale = (length[r[pick], a] - need[pick]) / (length[r[pick], a] - length[r[pick], b])
                    goals[j[loc[pick]], n] = tree.data[a] + scale[:, None] * (tree.data[b] - tree.data[a])
                else:
                    raise AssertionError("path too long")
        print(name, len(j), flush=True)
    assert np.isfinite(goals).all()
    np.savez(store("bend"), goals=goals, rev=rev)


if __name__ == "__main__":
    main()
