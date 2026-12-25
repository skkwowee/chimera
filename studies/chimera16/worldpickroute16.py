"""Directed approach to the dropper's position. Development only."""

from pathlib import Path

import numpy as np
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from worldpickview16 import main as run


def routes(t, meta, live, now, e, peer, full, a, b, mask, study=None):
    pos = now[:, :, :3]
    point = e[:, None, 2:5]
    gap = point - pos
    straight = np.linalg.norm(gap, axis=2)
    distance = straight.copy()
    heading = gap.copy()
    valid = np.zeros_like(live)
    for name, ids in meta.groupby("map").indices.items():
        ids = ids[e[ids, 5] > 0]
        if not len(ids):
            continue
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{name}.json")
        err, node = tree.query(pos[ids])
        off, dest = tree.query(point[ids, 0])
        roots, inv = np.unique(dest, return_inverse=True)
        for k in range(0, len(roots), 64):
            path, pred = dijkstra(adj.T, indices=roots[k : k + 64], return_predecessors=True)
            i, j = np.where(
                (inv[:, None] >= k) & (inv[:, None] < k + 64) & (err < 180) & (off[:, None] < 180) & live[ids]
            )
            h = ids[i]
            index = inv[i] - k
            cell = node[i, j]
            length = path[index, cell]
            good = np.isfinite(length)
            valid[h, j] = good
            distance[h[good], j[good]] = np.maximum(length[good], straight[h[good], j[good]])
            # Follow up to 12 links to the first node about one second ahead.
            for _ in range(12):
                step = pred[index, cell]
                move = (step >= 0) & (np.where(good, length, 0) - path[index, cell] < 220) & good
                if not move.any():
                    break
                cell[move] = step[move]
            turn = good & (cell != dest[i]) & (length > 250)
            heading[h[turn], j[turn]] = tree.data[cell[turn]] - pos[h[turn], j[turn]]
    assert (distance >= straight).all()
    print("mapped", valid[mask].sum(), live[mask].sum(), flush=True)

    def travel(length):
        eta = length / 230
        ct = np.where(live[:, 5:], eta[:, 5:], 99).min(1)
        return np.stack(
            [expit((2 - eta) * 3), expit((5 - eta) * 2), np.exp(-eta / 2), np.tanh((ct[:, None] - eta) / 2)], 2
        )

    def project(direction, velocity):
        unit = direction / np.linalg.norm(direction, axis=2, keepdims=True).clip(1)
        progress = (velocity * unit).sum(2)
        lateral = np.linalg.norm(velocity - unit * progress[:, :, None], axis=2)
        return np.stack([progress / 65, lateral / 65, progress / np.linalg.norm(velocity, axis=2).clip(1)], 2).clip(
            -1, 1
        )

    velocity = pos - t["x"][:, -1, :, :3]
    prior = t["x"][:, -1, :, :3] - t["x"][:, -4, :, :3]
    nav = travel(distance)
    direct = travel(straight)
    motion = project(heading, velocity)
    old = project(heading, prior)
    wrong = project(heading, velocity[np.arange(len(live))[:, None], peer])
    joint = np.concatenate([nav, motion], 2)
    if study is not None:
        return study(full, a, b, live, distance, joint, old, peer)
    designs = {
        "survival": full,
        "line": np.c_[full, direct[a, b]],
        "nav": np.c_[full, nav[a, b]],
        "straight": np.c_[full, direct[a, b], project(gap, velocity)[a, b]],
        "prior": np.c_[full, nav[a, b], old[a, b]],
        "swap": np.c_[full, nav[a, b], wrong[a, b]],
        "joint": np.c_[full, joint[a, b]],
        "peer": np.c_[full, joint[a, peer[a, b]]],
        "frozen": np.c_[full, nav[a, b], project(gap, velocity)[a, b]],
    }
    tests = (
        [(key, "survival") for key in designs if key != "survival"]
        + [("nav", "line")]
        + [("joint", key) for key in ["nav", "straight", "prior", "swap", "peer", "frozen"]]
    )
    return designs, joint, tests


if __name__ == "__main__":
    run(routes, "worldpickroute16")
