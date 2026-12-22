"""Aster. Who can take possession of the bomb after an injury?

Use player positions through the Salal impact tick only. Center on a
known carrier or Zinnia release. Also try projecting a manual release
by 180 units along yaw at 450 units per second, blocked by a straight
wall probe. These are fixed proxies. Compute route, movement, viewing
angles and smoke-adjusted lines to a torso at the proxy location. No
exact item position or future pickup information enters geometry.

For unheld clocks with a known release, identify the next collector
through +320. For held clocks require a fatal drop by the same holder
in +1..128 as the first later drop, followed by collection by +320.
Exclude same-tick pickup on a new fatal drop. Link pre-freeze releases
to the existing Leanbomb supplement. Keep all legal clocks even if
nobody collects. A safe recovery requires the collector to survive
another 128 ticks or through round end if sooner. Times and successor
slots are labels only. All stored slots use original T then CT order.
"""

from pathlib import Path

import numpy as np
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from willowfinvalue16 import CACHE, FILE, OUT, development
from zinniadrop16 import DROP

BANK = OUT / "asterbank-local.npz"


def label(t, d, record, wait, held, holder):
    with np.load(OUT / "refugegrid-local.npz") as f:
        start = f["start"][t["e"]]
        end = f["remaining"][t["e"]]
        plant = f["plant"][t["e"]] - t["clock"]
    now = t["clock"] - start
    with np.load(OUT / "leanbomb-freeze-local.npz") as f:
        g = dict(f)
    keys = list(zip(d.series, d.demo, d["round"], strict=True))
    extra = {
        keys[k]: (g["wait"][j] + 64 * d.seconds.iat[k], g["picker"][j])
        for j, k in enumerate(g["row"])
        if g["wait"][j] >= 0
    }
    frame = d.iloc[t["r"]].reset_index(drop=True)
    trigger = record[:, 0] > 0
    victim = np.full(len(now), 5)
    acquire = np.full(len(now), 99999)
    release = np.full(len(now), 99999)
    release[trigger] = 0
    for (s, m), ix in frame.groupby(["series", "demo"]).indices.items():
        table = np.load(OUT / "forkdrops_local" / f"{s}_{m}.npy")
        for i in ix:
            if not (held[i] or trigger[i]):
                continue
            tmp = table[table[:, 0] == frame["round"].iat[i]]
            if held[i]:
                batch = tmp[(tmp[:, 1] > now[i]) & (tmp[:, 1] <= now[i] + 128)]
                if not len(batch):
                    continue
                batch = batch[batch[:, 1] == batch[:, 1].min()]
                if len(batch) != 1:
                    continue
                event = batch[0]
                if event[2] != holder[i] or not event[3] or event[6] or event[1] >= now[i] + plant[i]:
                    continue
                release[i] = event[1] - now[i]
            elif record[i, 3]:
                key = keys[t["r"][i]]
                if key in extra:
                    lag, person = extra[key]
                    if lag > now[i]:
                        acquire[i] = lag - now[i]
                        victim[i] = person
                continue
            else:
                batch = tmp[tmp[:, 1] == now[i] - record[i, 1] * 64]
                assert len(batch) == 1
                event = batch[0]
            if event[4] > 0:
                acquire[i] = event[1] + event[4] - now[i]
                victim[i] = event[5]
    np.testing.assert_array_equal(wait[trigger], acquire[trigger])
    row = np.arange(len(held))
    death = t["dt"][row[:, None], t["order"]]
    lost = held & (release <= 128)
    np.testing.assert_array_equal(death[row, holder][lost], release[lost])
    take = acquire <= 320
    assert (acquire[take] > release[take]).all() and (victim[take] < 5).all()
    assert (death[row, victim][take] >= acquire[take]).all()
    safe = take & (death[row, victim] > np.minimum(acquire + 128, end))
    who = np.where(take, victim, 5)
    print("held, death release, recovered, safe", held.sum(), lost.sum(), (take & lost).sum(), (safe & lost).sum())
    print("ground, recovered, safe", trigger.sum(), (take & trigger).sum(), (safe & trigger).sum())
    return dict(release=release, acquire=acquire, safe=safe, who=who, plant=plant <= 960, end=end)


def views(t, d, record, held, holder):
    row = np.arange(len(held))
    x = t["pos"][row[:, None], t["order"], :4]
    live = x[:, :, 3, 5] > 0
    loc = x[row, holder, 3, :3]
    mark = np.where(held[:, None], loc, record[:, 4:7])
    toss = (record[:, 0] > 0) & (record[:, 2] == 0)
    rad = np.deg2rad(record[:, 7])
    move = np.c_[np.cos(rad), np.sin(rad), np.zeros(len(rad))] * np.minimum(180, 450 * record[:, 1:2]) * toss[:, None]
    frame = d.iloc[t["r"]].reset_index(drop=True)
    frame["seconds"] = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64
    sm = clouds(frame)
    out = np.zeros((len(row), 2, 10, 4), "f")
    target = np.stack([mark, mark + move], axis=1)
    for m, ids in frame.groupby("map").indices.items():
        folder = Path.home() / ".awpy"
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        tri = np.fromfile(folder / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = ids[toss[ids] & (record[ids, 1] > 0)]
        shift = np.array([0, 0, 40])
        if len(a):
            bad = a[~clear(scene, target[a, 0] + shift, target[a, 1] + shift)]
            target[bad, 1] = target[bad, 0]
        error, node = tree.query(target[ids])
        roots, inv = np.unique(node.ravel(), return_inverse=True)
        cost = dijkstra(adj.T, indices=roots).astype("f")
        r, i = np.where(live[ids])
        k = ids[r]
        eye = x[k, i, 3, :3].copy()
        eye[:, 2] += 64 - 18 * x[k, i, 3, 11]
        for j in range(2):
            for old, step in enumerate([3, 1]):
                pos = x[k, i, step, :3]
                err, p = tree.query(pos)
                dist = cost[inv.reshape(node.shape)[r, j], p]
                valid = (err < 180) & (error[r, j] < 180) & np.isfinite(dist)
                gap = np.linalg.norm(pos - target[k, j], axis=1)
                out[k, j, i, old] = np.where(valid, np.maximum(gap, dist), gap)
            chest = target[k, j] + [0, 0, 45]
            wall = clear(scene, eye, chest)
            out[k, j, i, 2] = wall
            out[k, j, i, 3] = wall & ~obscured(sm, k, eye, chest) & (x[k, i, 3, 14] <= 0)
        print(m, len(roots), flush=True)
        del mesh, scene, tri
    return dict(target=target, reach=out)


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(DROP) as f:
        np.testing.assert_array_equal(t["e"], f["e"])
        record, wait = f["record"], f["wait"]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(t["clock"], f["tick"])
        carried = f["fields"][:, :, 0]
    held = carried.any(1)
    holder = carried.argmax(1)
    assert not (held & (record[:, 0] > 0)).any()
    data = dict(r=t["r"], e=t["e"], held=held, holder=holder, record=record, active=held | (record[:, 0] > 0))
    data.update(label(t, d, record, wait, held, holder))
    data.update(views(t, d, record, held, holder))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in data.items():
                np.testing.assert_array_equal(v, f[k])
    else:
        np.savez(BANK, **data)


if __name__ == "__main__":
    main()
