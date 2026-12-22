"""Cerussite. Approximate approach routes between all live players.

Use a map's directed nav graph and nearest area centers at the trigger,
a quarter second later and the current pause. Require both centers
within 180 units and finite route, otherwise keep straight distance.
Cap below by Euclidean distance. At the pause compute the facing and
movement of each player relative to the first and third waypoints on
a shortest path to each other player, stopping at the destination.
Break ties as returned by SciPy. Spectator-only prefix. Development.
"""

from pathlib import Path

import numpy as np
from lazulitescore16 import OUT, setup
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = OUT / "cerussitebank-routes-local.npz"


def build():
    z, b, u, fr, _ = setup()
    me = np.arange(10)
    active = b["live"][:, :, None] & b["live"][:, None] & (me[:, None] != me)
    xyz = z["pos"][u][np.arange(len(u))[:, None, None], np.arange(3)[None, :, None], z["order"][u, None, :]]
    np.testing.assert_array_equal(xyz[:, 2, :, 5] > 0, b["live"])
    n = len(u)
    road = np.zeros((n, 3, 10, 10), "f")
    ok = np.zeros(road.shape, bool)
    cues = np.zeros((n, 10, 10, 6), "f")
    direct = np.linalg.norm(xyz[:, :, :, None, :3] - xyz[:, :, None, :, :3], axis=-1)
    for m, idx in fr.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{m}.json")
        here = xyz[idx]
        err, node = tree.query(here[..., :3])
        targets, off = np.unique(node, return_inverse=True)
        off = off.reshape(node.shape)
        # On the transposed graph, the predecessor of i on a path
        # from j is the next waypoint from i toward j on the real graph.
        length, prev = dijkstra(adj.T, indices=targets, return_predecessors=True)
        distance = length[off[:, :, None], node[:, :, :, None]]
        reliable = (err[:, :, :, None] <= 180) & (err[:, :, None] <= 180) & np.isfinite(distance) & active[idx, None]
        ok[idx] = reliable
        road[idx] = np.where(reliable, np.maximum(distance, direct[idx]), direct[idx])
        pos = here[:, 2, :, None, :3]
        yaw = np.deg2rad(here[:, 2, :, None, 3])
        axis = np.stack([np.cos(yaw), np.sin(yaw)], -1)
        vel = (pos - here[:, 1, :, None, :3]) / 62.5
        moving = node[:, 2, :, None]
        goal = node[:, 2, None, :]
        features = []
        for step in range(3):
            follow = prev[off[:, 2, None, :], moving]
            moving = np.where((follow < 0) | (moving == goal), moving, follow)
            if step == 1:
                continue
            delta = np.where((moving == goal)[..., None], here[:, 2, None, :, :3], tree.data[moving]) - pos
            unit = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(1)
            features.extend([(unit[..., :2] * axis).sum(-1), (unit * vel).sum(-1).clip(-1.5, 1.5), unit[..., 2]])
        cues[idx] = np.stack(features, -1) * reliable[:, 2, ..., None]
        print(m, len(targets), int(reliable[:, 2].sum()), flush=True)
    assert np.isfinite(cues).all() and np.isfinite(road).all()
    print("trusted", ok[:, 2].sum(), "of", active.sum(), "fallback", (active & ~ok[:, 2]).sum())

    def store(a):
        return np.rint(a * active[:, None]).astype("u2")

    return dict(u=u, road=store(road), direct=store(direct), ok=ok, cues=cues.astype("f2"))


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
