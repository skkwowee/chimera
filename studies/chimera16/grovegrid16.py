"""Current site access and response labels on the development injury grid.

Rank the two radar footprints by total T access at impact. Carry that
choice forward for scoring, even if the push changes direction. Access
uses nav distance to an approximate polygon with Euclidean fallback
as in tidehelp. No carrier inference. Closing and leaving need 150
units of route change and a surviving player. Occupy means alive and
within 500 route units at the horizon. At round end hold the final
available sampled location, updating casualties from tick events.
Site pressure is a proximity proxy. Only the fields site and motion,
built from the prefix alone, may enter forecasts. All event labels
start strictly after the injury. Local traces only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from deltagrid16 import read
from deltarisk16 import labels
from gapradar16 import sites
from history16 import OUT, development
from pairpaths16 import graph
from refugegrid16 import read as raw
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

FILE = OUT / "grovegrid-local.npz"
HORIZONS = (32, 128, 320)
ACTIONS = ("death", "frag", "trade", "deal", "hurt", "fire", "steps", "occupy", "close", "leave", "intact")


def align(z):
    ref = raw()
    keys = ["r", "tick", "i", "j"]

    def index(t):
        return pd.MultiIndex.from_arrays([t[k] for k in keys])

    rows = index(ref).get_indexer(index(z))
    assert (rows >= 0).all() and len(np.unique(rows)) == len(rows)
    tick = z["tick"]
    now = np.where(ref["off"] == 0)[0].item()
    x = ref["x"][rows]
    np.testing.assert_array_equal(z["x"][:, -1], x[:, now])
    plant = ref["plant"][rows] - tick
    assert np.all(plant > 0)
    future = []
    for horizon in HORIZONS:
        end = np.minimum(horizon, z["remaining"])
        pick = np.searchsorted(ref["off"], end, side="right") - 1
        pos = x[np.arange(len(x)), pick]
        live = z["live"] & (z["died"] > horizon)
        assert np.all(pos[live, 5] > 0)
        future.append(pos)
    return np.stack([z["x"][:, 0], z["x"][:, 1], z["x"][:, -1], *future], axis=1), plant


def routes(d, r, x):
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    route = np.zeros((*x.shape[:3], 2), "f")
    for m, idx in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        pos = x[idx, :, :, :3]
        err, node = tree.query(pos)
        for k, roots in enumerate(sites(m, tree.data, info["de_" + m])):
            direct = cKDTree(tree.data[roots]).query(pos)[0]
            length = dijkstra(adj.T, indices=roots, min_only=True)[node]
            route[idx, :, :, k] = np.where((err < 180) & np.isfinite(length), np.maximum(direct, length), direct)
    return route


def prefix(x, dist, live):
    assert x.shape[1] == dist.shape[1] == 3
    score = np.exp(-dist / 850) * live[:, None, :, None]
    site = score[:, 2, :5].sum(1).argmax(1)
    n = len(live)
    u = np.arange(n)
    lead = dist[u, :, :, site]
    lag = dist[u, :, :, 1 - site]
    team = score[:, 2].reshape(n, 2, 5, 2).sum(2)
    here = lead[:, 2]
    there = lag[:, 2]
    nearby = np.exp(-here / 850)
    turn = degrees(x[:, 2])
    friend = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    face = np.exp(-turn / 25) * live[:, None, :] * nearby[:, None, :]
    pack = []
    for i in [0, 1]:
        for j in [site, 1 - site]:
            pack.append(team[u, i, j, None])
    base = [
        here / 2000,
        there / 2000,
        nearby,
        np.exp(-there / 850),
        here < 500,
        here < 200,
        nearby * (np.arange(10) < 5),
        (face * friend).max(2),
        (face * ~friend).max(2),
        *pack,
    ]
    velocity = x[:, 2, :, :3] - x[:, 1, :, :3]
    yaw = np.deg2rad(x[:, 2, :, 3])
    along = (velocity[:, :, 0] * np.cos(yaw) + velocity[:, :, 1] * np.sin(yaw)) / 125
    motion = [along]
    for v in [lead, lag]:
        for i in [0, 1]:
            change = ((v[:, i] - v[:, 2]) / 250).clip(-1, 1)
            motion.extend([change, abs(change), change * nearby])

    def stack(cols):
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype("f") * live[:, :, None]

    return site, stack(base), stack(motion)


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    times = np.full((len(z["r"]), 10, 4), 999, np.int16)
    for q, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        left, right = np.searchsorted(log[:, 0], [r, r + 1])
        _, clock, i, j, gun, kind, dmg = log[left:right].T
        dt = clock - t
        ok = (dt > 0) & (dt <= 320) & (i >= 0)
        hit = ok & (j >= 0) & (i // 5 != j // 5) & (gun == 1) & (kind == 0) & (dmg > 0)
        for k, (slot, use) in enumerate(
            [(i, hit), (j, hit), (i, ok & (gun == 1) & (kind == 2)), (i, ok & (kind == 3))]
        ):
            np.minimum.at(times[q, :, k], slot[use], dt[use])
    return times


def main():
    d = development()[0]
    z = read()
    r = z["r"]
    live = z["live"]
    poses, plant = align(z)
    route = routes(d, r, poses)
    lead, site, motion = prefix(poses[:, :3], route[:, :3], live)
    times = events(z)
    past = (times < 999) & ((~live[:, :, None]) | (times > z["died"][:, :, None]))
    assert not past[:, :, :3].any()
    times[past] = 999
    dist = route[np.arange(len(r)), :, :, lead]
    rows = []
    target = []
    for k, t in enumerate(HORIZONS):
        dead = z["died"] <= t
        alive = live & ~dead
        frag = np.zeros_like(live)
        trade = frag.copy()
        a, b = np.where(dead & (z["killer"] >= 0))
        i = z["killer"][a, b]
        frag[a, i] = True
        np.logical_or.at(trade, (a, i), z["trade"][a, b])
        nextdist = dist[:, 3 + k]
        move = dist[:, 2] - nextdist
        occupy = alive & (nextdist <= 500)
        close = alive & (move >= 150)
        leave = alive & (move <= -150)
        intake = alive & (times[:, :, 1] > t)
        y = np.stack([dead, frag, trade, *(times[:, :, j] <= t for j in range(4)), occupy, close, leave, intake], 2)
        assert not y[~live].any()
        target.append(y)
        rows.append(
            dict(
                ticks=t,
                n=len(r),
                players=live.sum(),
                steps_after_death=past.sum(),
                end=(z["remaining"] < t).sum(),
                plant=(plant <= t).sum(),
                **dict(zip(ACTIONS, y.sum((0, 1)), strict=True)),
            )
        )
    y = np.stack(target, axis=2)
    check = labels(z)
    np.testing.assert_array_equal(y[:, :, 1, :3], check[:, :, :3])
    np.testing.assert_array_equal(y[:, :, 2, :2], check[:, :, 4:6])
    np.savez(FILE, r=r, tick=z["tick"], site=site, motion=motion, lead=lead, times=times, y=y, plant=plant, dist=dist)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "grovegrid.csv", index=False)


if __name__ == "__main__":
    main()
