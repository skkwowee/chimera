"""Match CT survivors at clean deaths with no-loss reads in other rounds with count, kit and clock controls."""

import numpy as np
from crocoiteeuclasebobbindata16 import data, read, store
from crocoiteeuclaseheddlefield16 import axis, unit
from crocoiteeuclaseheddlefield16 import store as heddle
from crocoiteeuclaseweavedata16 import store as weave


def main():
    b, d, src, n, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    o = read("data", store)
    k = np.array(
        [r for r in range(len(src)) if r > 0 and n["r"][r - 1] == n["r"][r] and n["tick"][r] - n["tick"][r - 1] == 64]
    )
    k = k[np.all(g["live"][k] == g["live"][k - 1], axis=1)]
    l = np.flatnonzero(o["core"] & ((o["x"][:, 0, :, 0] > 0).sum(1) == o["live"].sum(1) + 1))

    def cat(a, b):
        return np.concatenate([a, b])

    r = cat(o["r"][l], n["r"][k])
    age = cat(o["age"][l], n["age"][k])
    bomb = cat(o["bomb"][l], n["bomb"][k])
    live = cat(o["live"][l], g["live"][k])
    kit = cat(o["kit"][l], h["kit"][k])
    path = cat(o["path"][l, -1], g["path"][k])
    x = cat(o["x"][l][:, [0, 32, 64]], np.stack([n["x"][k - 1, -1], n["x"][k, 0], n["x"][k, -1]], 1)).astype(float)
    count = live.reshape(-1, 2, 5).sum(2)
    slack = 41 - age[:, None] / 64 - np.where(kit, 5, 10) - (path - 60).clip(0) / 230
    best = np.where(live[:, 5:], slack[:, 5:], -90).max(1)
    i, j = np.where(live & (np.arange(10) >= 5))
    multi = count[i, 1] >= 2
    pos = x[i, :, j, 2:5]
    dist = np.linalg.norm(pos - bomb[i, None], axis=2)
    # Both half-second velocities projected on the same direction at the center.
    direction = unit(bomb[i] - pos[:, 1])
    delta = np.diff(pos, axis=1)
    speed = 2 * np.linalg.norm(delta, axis=2)
    advance = 2 * (delta * direction[:, None]).sum(2)
    facing = (axis(x[i, :, j]) * direction[:, None]).sum(2)
    metrics = np.c_[advance, speed, facing[:, [0, 2]]]
    controls = np.flatnonzero(i >= len(l))
    groups = {}
    for a in controls:
        key = (*count[i[a]], kit[i[a], j[a]], kit[i[a]].any())
        groups.setdefault(key, []).append(a)
    series = d.series.to_numpy()[r[i]]
    maps = d["map"].to_numpy()[r[i]]
    out = []
    for a in np.flatnonzero(i < len(l)):
        event = l[i[a]]
        if o["v"][event] < 5:
            continue
        ids = np.asarray(groups.get((*count[i[a]], kit[i[a], j[a]], kit[i[a]].any()), []), int)
        ids = ids[
            (r[i[ids]] != r[i[a]]) & (abs(age[i[ids]] - age[i[a]]) <= 128) & (abs(best[i[ids]] - best[i[a]]) <= 2)
        ]
        for name, ok in enumerate([np.ones(len(ids), bool), maps[ids] == maps[a], series[ids] == series[a]]):
            pool = ids[ok]
            if not len(pool):
                continue
            z = np.c_[
                (dist[pool, 1] - dist[a, 1]) / 300,
                (speed[pool, 0] - speed[a, 0]) / 100,
                (advance[pool, 0] - advance[a, 0]) / 100,
                (age[i[pool]] - age[i[a]]) / 128,
                (best[i[pool]] - best[i[a]]) / 2,
            ]
            hit = pool[np.argmin((z * z).sum(1))]
            out.append((a, hit, name, event))
    left, right, scope, event = np.array(out).T
    print(len(l), len(k), np.bincount(scope))
    np.savez(
        store("match"),
        left=metrics[left],
        right=metrics[right],
        scope=scope,
        event=event,
        r=r[i[left]],
        control=r[i[right]],
        slot=j[left],
        multi=multi[left],
        r0=dist[left, 1],
        r1=dist[right, 1],
    )


if __name__ == "__main__":
    main()
