"""Can a shooter strafe to keep the victim exposed?
Use Crocoite aid's 500 ms impact cohort and its full fixed-cover model.
Propagate living enemies horizontally 250 ms at their trailing speed,
stopping at the start if head travel is blocked. Probe 16 victim
destinations and the origin. Static smoke and geometry only. Controls
change the enemy trajectories while keeping victim motion fixed.
Development spectator analysis only. No physical reachability assumed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteaidcover16 import TriangleMesh, clear, clouds, eye, g, m, obscured, prepare, read, rtcore_scene


def extrapolate(meta, r, tick, i, j):
    z = read()

    def key(r, t, i, j):
        return (100 * r.astype(np.int64) + 10 * i + j) * 10**7 + t

    idx = key(z["r"], z["tick"], z["i"], z["j"])
    goal = key(r, tick, i, j)
    order = idx.argsort()
    ix = order[np.searchsorted(idx[order], goal)]
    np.testing.assert_array_equal(idx[ix], goal)
    meta = meta.copy()
    meta["seconds"] = (tick - z["start"][ix]) / 64
    prev, past, now = z["x"][ix][:, np.searchsorted(z["off"], [-32, -16, 0])].transpose(1, 0, 2, 3)

    def velocity(x, y):
        v = x[:, :, :3] - y[:, :, :3]
        v[np.linalg.norm(v, axis=2) > 85] = 0
        v[:, :, 2] = 0
        return v

    v = velocity(now, past)
    n = len(ix)
    a = np.arange(n)
    slots = np.arange(10)
    foe = (slots // 5 != j[:, None] // 5) & (now[:, :, 5] > 0)
    peer = np.where(foe, slots, 10)
    peer = np.where(foe[:, :, None] & (slots[None, :, None] < slots[None, None, :]), peer[:, None, :], 10).min(2)
    peer = np.where(peer == 10, foe.argmax(1)[:, None], peer)
    moves = dict(
        fixed=0 * v,
        project=v,
        reverse=-v,
        older=velocity(past, prev),
        wrong=v[a[:, None], peer],
        shooter=v * (slots == i[:, None])[:, :, None],
    )
    smoke = clouds(meta)
    eyes = eye(now)
    victim = now[a, j]
    head = eye(victim)
    body = victim[:, :3].copy()
    body[:, 2] += 45 - 14 * victim[:, 11]
    theta = np.arange(8) * np.pi / 4
    axis = np.stack([np.cos(theta), np.sin(theta), np.zeros(8)], 1).astype("f")
    offsets = np.vstack([np.zeros((1, 3), "f"), 36 * axis, 76 * axis])
    free = np.zeros((n, 17), bool)
    seen = {name: np.zeros((n, 17, 10), bool) for name in moves}
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q = np.repeat(ids, 16)
        delta = np.tile(offsets[1:], (len(ids), 1))
        free[ids, 0] = True
        free[ids, 1:] = (clear(scene, head[q], head[q] + delta) & clear(scene, body[q], body[q] + delta)).reshape(
            -1, 16
        )
        row, h, u = np.where(free[ids, :, None] & foe[ids, None, :])
        b = ids[row]
        end = body[b] + offsets[h]
        top = head[b] + offsets[h]
        for design, motion in moves.items():
            step = motion.copy()
            k, s = np.where(foe[ids] & (np.linalg.norm(motion[ids], axis=2) > 0))
            if len(k):
                at = ids[k]
                start = eyes[at, s]
                blocked = ~clear(scene, start, start + step[at, s])
                step[at[blocked], s[blocked]] = 0
            start = eyes[b, u] + step[b, u]
            view = clear(scene, start, end) | clear(scene, start, top)
            loc = np.flatnonzero(view)
            view[loc] &= ~obscured(smoke, b[loc], start[loc], end[loc])
            seen[design][b, h, u] = view
        del mesh, scene, tri
    direction = v[a, j]
    dot = direction @ axis.T / np.linalg.norm(direction, axis=1, keepdims=True).clip(16)

    def features(state):
        safe = (free[:, 1:] & ~state[:, 1:].any(2)).reshape(n, 2, 8)
        pair = (free[:, 1:] & ~state[a, 1:, i]).reshape(n, 2, 8)
        return np.c_[
            ~state[a, 0, i],
            state[:, 0].sum(1),
            pair.mean(2),
            safe.mean(2),
            safe.any(2),
            (safe * dot[:, None, :]).mean(2),
            (safe * dot[:, None, :]).max(2),
        ]

    return {name: features(state) for name, state in seen.items()}


def main():
    d, r, tick, i, j, models, y, safe = prepare()
    ext = extrapolate(d.iloc[r].reset_index(drop=True), r, tick, i, j)
    np.testing.assert_allclose(ext["fixed"][:, 4:6], safe[:, :2])
    xs = {"cover": models["full"]}
    for name, x in ext.items():
        xs[name] = np.c_[models["full"], x]
    ids, inv = np.unique(r, return_inverse=True)

    def reduce(x):
        out = np.zeros((len(ids), x.shape[1]))
        np.add.at(out, inv, x)
        return out / np.bincount(inv)[:, None]

    rows = []
    keys = ["all", "strict_break", "original", "victim_dead", "shooter_dead", "win"]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        losses = {}
        for name, x in xs.items():
            pred = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x, tr)
                coef = np.stack([m.logistic(train, target, penalty=60) for target in y[tr].T], 1)
                pred[te] = m.expit(st(x[te]) @ coef)
            losses[name] = reduce((pred - y) ** 2)
            print(split, name, losses[name].mean(0).round(6))
            if name == "project":
                for target, cut in ((0, 0.5), (1, 0.25), (3, 0.6)):
                    p = pred[:, target]
                    q = np.flatnonzero(p >= cut)
                    q = q[np.lexsort((-p[q], tick[q], r[q]))]
                    q = q[np.unique(r[q], return_index=True)[1]]
                    hits = q[y[q, target] > 0]
                    misses = q[y[q, target] == 0]
                    rows.append(
                        dict(
                            panel="alert",
                            scope="first",
                            design=name,
                            split=split,
                            endpoint=keys[target],
                            cut=cut,
                            n=len(q),
                            eligible=len(ids),
                            hits=len(hits),
                            one=p[q].mean(),
                            two=y[q, target].mean(),
                        )
                    )
                    if split == "strict":
                        for group in (hits, misses):
                            if len(group):
                                u = group[p[group].argmax()]
                                print(
                                    "example",
                                    keys[target],
                                    d.iloc[r[u]].demo,
                                    d.iloc[r[u]]["round"],
                                    tick[u],
                                    g.slot(i[u]),
                                    g.slot(j[u]),
                                    p[u],
                                    y[u],
                                )
        for name, v in losses.items():
            if name != "project":
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    "round",
                    name + "_vs_project",
                    keys,
                    v,
                    losses["project"],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyescape.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
