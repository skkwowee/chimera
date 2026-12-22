"""Cassiterite. Find firing positions and counterfire before a possible duel.

At each preplant development pause use only current and earlier positions.
Sample nearby navigation centers around each participant and the midpoint.
Take the least directed travel to an unobstructed torso ray including
the current eye position. Also compute the corresponding Euclidean cost.
If no point qualifies, use distance to the opponent as a fallback and
flag it. For each first reachable point, estimate which other opponents
have a static line to it, and which teammates can see the target from
their current positions. These spectator features ignore doors, active
utility and future motion. They measure opportunities, not perception.
"""

from pathlib import Path

import numpy as np
from forkangle16 import Angles
from lazulitescore16 import OUT, setup
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import clear

FILE = OUT / "cassiteritebank-lines-local.npz"


def norm(x):
    return np.linalg.norm(x, axis=-1)


def build():
    z, b, u, fr, _ = setup()
    n = len(u)
    pos = z["pos"][u][np.arange(n)[:, None, None], np.arange(3)[None, :, None], z["order"][u, None, :]]
    now = pos[:, 2]
    np.testing.assert_array_equal(now[:, :, 5] > 0, b["live"])
    side = np.arange(10) // 5
    live = b["live"]
    active = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    out = np.zeros((*active.shape, 12), "f")
    eyes = now[:, :, :3].astype(float)
    eyes[..., 2] += 64 - 18 * now[:, :, 11]
    torso = now[:, :, :3].astype(float)
    torso[..., 2] += 45 - 14 * now[:, :, 11]
    feet = now[:, :, :3].astype(float)
    for m, idx in fr.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{m}.json")
        geo = Angles(m, tree)

        def sight(x, y, scene=geo.scene):
            a, both = np.broadcast_arrays(x, y)
            return clear(scene, a.reshape(-1, 3), both.reshape(-1, 3)).reshape(a.shape[:-1])

        q, i, j = np.where(active[idx])
        r = idx[q]
        start = feet[r, i]
        end = feet[r, j]
        gap = norm(end - start)
        snap, area = tree.query(start, k=14)
        dest = tree.query(end, k=10)[1]
        mid = tree.query(0.5 * (start + end), k=6)[1]
        cand = np.c_[area, mid, dest]
        roots, which = np.unique(area[:, 0], return_inverse=True)
        costs = dijkstra(adj, indices=roots).astype("f")
        path = costs[which[:, None], cand]
        valid = snap[:, 0] < 180
        fallback = np.where(valid & np.isfinite(path[:, -10]), np.maximum(gap, path[:, -10]), gap)
        rays = sight(tree.data[cand] + [0, 0, 64], torso[r, j, None])
        here = sight(eyes[r, i], torso[r, j])
        dist = norm(tree.data[cand] - start[:, None])
        costs_line = np.where(rays & valid[:, None], np.maximum(dist, path), np.inf)
        best = costs_line.min(1)
        used = ~here & np.isfinite(best)
        point = np.where(used[:, None], tree.data[cand[np.arange(len(r)), costs_line.argmin(1)]], start)
        travel = np.where(here, 0, np.where(used, best, fallback))
        free = np.where(here, 0, np.minimum(np.where(rays, dist, np.inf).min(1), gap))
        diff = point - start
        unit = diff / norm(diff).clip(1)[:, None]
        yaw = np.deg2rad(now[r, i, 3])
        vel = (feet[r, i] - pos[r, 1, i, :3]) / 62.5
        face = unit[:, 0] * np.cos(yaw) + unit[:, 1] * np.sin(yaw)
        speed = (unit * vel).sum(1).clip(-1.5, 1.5)
        # Exclude the duel opponent. Use other opponents' current eyes.
        peer = (j // 5 * 5)[:, None] + np.arange(5)
        rival = live[r[:, None], peer] & (peer != j[:, None])
        before = sight(eyes[r[:, None], peer], torso[r, i, None]) & rival
        after = sight(eyes[r[:, None], peer], np.where(used[:, None], point + [0, 0, 45], torso[r, i])[:, None]) & rival
        out[r, i, j] = np.column_stack(
            [
                travel,
                free,
                here,
                used,
                rays[:, :14].mean(1),
                rays.mean(1),
                face,
                speed,
                before.sum(1),
                after.sum(1),
                (after & ~before).sum(1),
                norm(point - end),
            ]
        )
        print(m, len(r), here.sum(), used.sum(), (after.any(1) & used).sum(), flush=True)
        del costs, geo, sight
    vals = out[active]
    assert np.isfinite(vals).all() and vals[:, :2].min() >= 0
    print(len(vals), vals[:, 2:4].sum(0), ((vals[:, 0] <= 250) & (vals[:, 2] == 0)).sum())
    return dict(u=u, lines=vals.astype("f2"), active=active)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
