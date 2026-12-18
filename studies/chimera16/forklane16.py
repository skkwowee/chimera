"""Project each attacker along shortest routes and freeze defender views at forecast."""

import numpy as np
from forkangle16 import Angles
from forkpath16 import regions
from history16 import DEST, OUT, development
from risknav16 import centers, masks
from scipy.sparse.csgraph import dijkstra
from social16 import peer_index


def trace(tree, paths, pred, start):
    ids = [start]
    while paths[start] - paths[ids[-1]] < 500 and pred[ids[-1]] >= 0:
        ids.append(pred[ids[-1]])
        assert len(ids) <= len(paths)
    s = paths[start] - paths[ids]
    assert (np.diff(s) >= 0).all()
    return np.stack([np.interp([125, 250, 375, 500], s, v) for v in tree.data[ids].T], 1)


def main():
    d, h, _, _ = development()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    smoke = centers(d, h)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 2] > 0
    state = h[:, -1]
    live = state[:, :, 5] > 0
    peer = peer_index(live)
    xyz = np.full((len(d), 2, 5, 4, 3), np.nan, "f")
    watch = np.zeros((len(d), 2, 5, 4, 5, 4), bool)
    last = None
    for name, tree, adj, use, _, groups in regions(d, h, zone, inv):
        if name != last:
            angles = Angles(name, tree)
            last = name
            print(name, flush=True)
        err, node = tree.query(state[use, :5, :3])
        for k, roots in enumerate(groups):
            paths, pred, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
            ok = (err < 180) & live[use, :5] & np.isfinite(paths[node])
            for i, a in zip(*np.where(ok), strict=True):
                xyz[use[i], k, a] = trace(tree, paths, pred, node[i, a])
        for r in use:
            ids = np.flatnonzero(live[r, 5:]) + 5
            valid = np.isfinite(xyz[r, ..., 0])
            nodes = xyz[r][valid]
            if not len(ids) or not len(nodes):
                continue
            x = state[r, ids].copy()
            wall, v, turn = masks(angles.scene, x, nodes, scope[r, ids], smoke[r])
            x[:, 3:5] = state[r, peer[r, ids], 3:5]
            alt = masks(angles.scene, x, nodes, scope[r, ids], smoke[r])[1]
            flags = np.stack([wall, v, turn, alt], 2)
            flags[:, :, 1:] &= ~flash[r, ids, None, None]
            for i, j in enumerate(ids):
                watch[r, ..., j - 5, :][valid] = flags[i]
    assert not (watch[..., 1:] & ~watch[..., :1]).any()
    np.savez_compressed(OUT / "forklane-local.npz", xyz=xyz, watch=watch)


if __name__ == "__main__":
    main()
