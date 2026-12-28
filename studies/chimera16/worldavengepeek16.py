"""Walkable area centers offering a potential shot at a frozen target. Development only."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from worldavengeroute16 import OUT, callback, compare, core, development, fit, run


def angles(now, delta, u, s, v, data):
    t = core()
    frame = development()[0].iloc[t["r"]].reset_index(drop=True)
    fog = clouds(frame.assign(seconds=t["clock"] + (delta + 16) / 64))
    eye = now[:, :, :3].copy()
    body = eye.copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    best = np.full((len(u), 2), np.inf)
    best[data["flash"][:, 0] > 0] = 0
    for name, ids in frame.groupby("map").indices.items():
        edges = np.flatnonzero(np.isin(u, ids) & (now[u, s, 14] < 0.1) & np.isinf(best[:, 1]))
        if not len(edges):
            continue
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = now[u[edges], s[edges], :3]
        off, node = tree.query(origin)
        for start in range(0, len(edges), 128):
            batch = edges[start : start + 128]
            local = slice(start, start + 128)
            cost = dijkstra(adj, indices=node[local], limit=460) + off[local, None]
            i, j = np.where((cost <= 460) & (off[local, None] < 180))
            if not len(i):
                continue
            e = batch[i]
            src = tree.data[j].copy()
            src[:, 2] += 64
            head = eye[u[e], v[e]]
            torso = body[u[e], v[e]]
            line = clear(scene, src, head) | clear(scene, src, torso)
            use = np.flatnonzero(line)
            if not len(use):
                continue
            smoke = obscured(fog, u[e[use]], src[use], torso[use])
            for col, sel in enumerate([use, use[~smoke]]):
                np.minimum.at(best[:, col], e[sel], cost[i[sel], j[sel]])
        del mesh, scene, tri
    assert (best[:, 0] <= best[:, 1]).all()
    out = np.zeros((len(now), 10, 10, 2))
    out[u, s, v] = np.exp(-best / 230)
    return out


def study(
    rows,
    split,
    meta,
    g,
    use,
    k,
    a,
    idx,
    h,
    now,
    actor,
    enemy,
    cache,
    args,
    features,
    tests,
    truth,
    lead,
    w,
    fold,
    pool,
    nav,
    valid,
    calls,
    *,
    audit,
):
    _, u, s, v, *_ = cache["inputs"]
    if "angles" not in cache:
        cache["angles"] = angles(now, args[20], u, s, v, cache["inputs"][-1])
    rays = cache["angles"]
    peer = rotate(now[:, :, 5] > 0)

    def summarize(z):
        z = z * enemy
        return np.c_[z.max(1), z.sum(1)]

    for name, target, col in [("peek", a, 1), ("dry", a, 0), ("wrong", peer[k, a], 1)]:
        x = summarize(rays[k, :, target, col])
        features[name] = np.c_[features["both"], x]
    tests.extend([("peek", "both"), ("peek", "dry"), ("peek", "wrong")])
    n = pool(np.ones(len(k)))
    cur = cache["inputs"][-1]
    e = v == actor[u]
    np.testing.assert_array_equal(s[e], a)
    line = cur["flash"][e]
    direct = np.linalg.norm(now[k, a, :3] - now[k, actor[k], :3], axis=1)
    route = nav[1, h, a, actor[k]]
    new = rays[k, a, actor[k], 1]
    dry = rays[k, a, actor[k], 0]
    wrong = rays[k, a, peer[k, actor[k]], 1]
    np.testing.assert_array_equal(new == 1, line[:, 0] > 0)
    basic = np.c_[
        np.ones(len(k)),
        n[k],
        now[k, a, 5] / 100,
        now[k, actor[k], 5] / 100,
        np.exp(-direct / 650),
        line,
        cur["hit"][e],
        np.exp(-route / 650),
        valid[1, h, a, actor[k]],
    ]
    bank = {"baseline": basic, "peek": np.c_[basic, new], "dry": np.c_[basic, dry], "wrong": np.c_[basic, wrong]}
    for scope, event, dt in [("trade", truth, lead), ("damage", a == cache["damage"][0][k], cache["damage"][1])]:
        scores = {}
        for key, z in bank.items():
            co = fit(z, event, h, w[:, idx], True, pen=30)
            rate = np.exp((z * co[fold[k]]).sum(1))
            p = rate / (1 + pool(rate)[k])
            err = pool(p - event) ** 2
            scores[key] = np.c_[err, pool((p - event) ** 2) + err]
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            chosen = np.full(len(g), len(k))
            np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            for cutoff in [0.2, 0.4, 0.6]:
                sel = use & (peak >= cutoff)
                good = sel & np.r_[event, False][chosen]
                audit.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        threshold=cutoff,
                        reads=use.sum(),
                        pairs=use[k].sum(),
                        open_now=(use[k] & (new == 1)).sum(),
                        potential=(use[k] & (new > 0) & (new < 1)).sum(),
                        smoke=(use[k] & (dry > new)).sum(),
                        changed=(use[k] & (new != wrong)).sum(),
                        events=pool(event)[use].sum(),
                        calls=sel.sum(),
                        correct=good.sum(),
                        false=(sel & ~good).sum(),
                        expected=peak[sel].sum(),
                        half=(good & (dt >= 0.75)).sum(),
                        second=(good & (dt >= 1.25)).sum(),
                    )
                )
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "peek_" + scope,
            split,
            scores,
            [("peek", j) for j in ["baseline", "dry", "wrong"]],
            ["event", "player"],
        )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, calls, audit = [], [], []
    run(partial(callback, cache={}, rows=rows, calls=calls, extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", calls), ("audit", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengepeek16_{key}.csv", index=False, float_format="%.10f")
