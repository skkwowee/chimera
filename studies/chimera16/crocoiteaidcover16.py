"""Forecast recovery from all enemy lines at a fresh preplant injury.

Require the shooter, victim and a teammate of the victim alive at impact
and a clear smoke-adjusted shooter line. Give every round equal evaluation
weight. At +32 ticks count a break when the victim survives with no open
line from any surviving enemy. Require the round still active and at least
one enemy remaining. Strict break additionally requires the shooter alive.
Do not exclude later deaths, plants or short rounds at selection.

Move only the victim to hypothetical points 36 or 76 units away in eight
directions, testing head and torso travel against static geometry. Recheck
all enemies at impact positions with current smoke. Neither acceleration,
collision hulls, moving enemies nor smoke changes are simulated. Compare
motion direction through impact, reversed motion, and a living teammate's
motion. Use fixed development folds and series intervals. This spectator
measure cannot establish what the victim knew, intended or could reach.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitearcview16 import development, forward, g, k, lines, m, read
from scoroditevalue16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene


def opportunities(meta, x, i, j, foe):
    n = len(x)
    a = np.arange(n)
    v = x[a, j]
    head = eye(v)
    torso = v[:, :3].copy()
    torso[:, 2] += 45 - 14 * v[:, 11]
    face = eye(x)
    smoke = clouds(meta)
    theta = np.pi * np.arange(8) / 4
    axis = np.stack([np.cos(theta), np.sin(theta), np.zeros(8)], 1).astype("f")
    offsets = (axis[None, :, :] * np.array([36, 76], dtype="f")[:, None, None]).reshape(-1, 3)
    free = np.zeros((n, len(offsets)), bool)
    seen = np.zeros((n, len(offsets), 10), bool)
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q = np.repeat(ix, len(offsets))
        displacement = np.tile(offsets, (len(ix), 1))
        allow = clear(scene, head[q], head[q] + displacement) & clear(scene, torso[q], torso[q] + displacement)
        free[ix] = allow.reshape(-1, len(offsets))
        row, s = np.where(foe[q] & allow[:, None])
        u = q[row]
        start = face[u, s]
        end = torso[u] + displacement[row]
        view = clear(scene, start, end) | clear(scene, start, head[u] + displacement[row])
        loc = np.flatnonzero(view)
        view[loc] &= ~obscured(smoke, u[loc], start[loc], end[loc])
        seen[u, row % len(offsets), s] = view
        del mesh, scene, tri

    def fractions(mat):
        q = mat.reshape(n, 2, 8)
        return np.c_[q.mean(2), q.any(2)]

    safe = free & ~seen.any(2)
    pair = free & ~seen[a, :, i]

    def course(velocity):
        vx = velocity.copy()
        vx[:, 2] = 0
        vx /= np.linalg.norm(vx, axis=1, keepdims=True).clip(16)
        dot = vx @ axis.T
        return np.c_[
            (safe.reshape(n, 2, 8) * dot[:, None, :]).max(2), (safe.reshape(n, 2, 8) * dot[:, None, :]).mean(2)
        ]

    return fractions(free), fractions(pair), fractions(safe), course


def prepare():
    d = development()[0]
    z = read()
    f = lines()
    zero = np.flatnonzero(z["off"] == 0)[0]
    later = np.flatnonzero(z["off"] == 32)[0]
    prior = np.flatnonzero(z["off"] == -16)[0]
    x = z["x"][:, zero]
    slot = np.arange(10)
    live = x[:, :, 5] > 0
    q = np.arange(len(x))
    i, j = z["i"], z["j"]
    mates = (j[:, None] // 5 == slot // 5) & (j[:, None] != slot) & live
    ix = np.flatnonzero(live[q, i] & live[q, j] & mates.any(1))
    with np.load(m.OUT / "refugeally-local.npz") as c:
        for key in ("r", "tick", "i", "j"):
            np.testing.assert_array_equal(z[key][ix], c[key])
        sel = c["clear"][np.arange(len(ix)), 1, i[ix], j[ix]]
        rays = c["clear"][sel]
        angle = c["angle"][sel, 1]
        ix = ix[sel]
    r, tick, i, j = [z[key][ix] for key in ("r", "tick", "i", "j")]
    a = np.arange(len(ix))
    x = x[ix]
    live = live[ix]
    same = slot // 5 == j[:, None] // 5
    foe = (~same) & live
    meta = d.iloc[r].reset_index(drop=True)
    meta["seconds"] = (tick - z["start"][ix]) / 64
    velocity = x[:, :, :3] - z["x"][ix, prior, :, :3]
    velocity[np.linalg.norm(velocity, axis=2) > 85] = 0
    gap = x[a, i, :3] - x[a, j, :3]
    dist = np.linalg.norm(gap, axis=1).clip(1)
    cols = [j < 5, meta.seconds.to_numpy() / 100, z["dmg"][ix] / 100, dist / 1000, abs(gap[:, 2]) / 128]
    for team, u, v in ((foe, i, j), (same & live, j, i)):
        active = x[a, u]
        err = angle[a, u, v]
        speed = velocity[a, u]
        cols.extend(
            [
                team.sum(1),
                (team * x[:, :, 5]).sum(1) / 100,
                (team * x[:, :, 7]).sum(1) / 4500,
                active[:, 5] / 100,
                active[:, 6] / 100,
                active[:, 7] / 4500,
                active[:, 8] == 0,
                active[:, 9],
                active[:, 10],
                active[:, 11],
                active[:, 14] > 0,
                np.exp(-err / 6),
                np.exp(-err / 30),
                np.linalg.norm(speed, axis=1) / 60,
                (speed * gap).sum(1) / dist / 60,
            ]
        )
    base = np.column_stack(cols)
    q = rays[a, 1, :, j] & foe
    aligned = np.exp(-angle[a, :, j] / 8) * q * (x[:, :, 14] <= 0)
    now = np.c_[
        base, q.sum(1), aligned.sum(1), rays[a, 1, :, i].sum(1), f["forward"][ix, zero] / 4, f["back"][ix, zero] / 4
    ]
    old = np.c_[now, rays[a, 0, :, j].sum(1), f["forward"][ix, prior] / 4, f["forward"][ix, zero - 1] / 4]
    room, pair, safe, course = opportunities(meta, x, i, j, foe)
    ally = mates[ix].argmax(1)
    trajectory = velocity[a, j]
    movement = np.c_[old, room]
    geo = np.c_[movement, safe]
    models = dict(
        base=base,
        now=now,
        history=old,
        room=movement,
        pair=np.c_[movement, pair],
        geo=geo,
        full=np.c_[geo, course(trajectory)],
        wrong=np.c_[geo, course(velocity[a, ally])],
        reverse=np.c_[geo, course(-trajectory)],
    )
    life = z["x"][ix, later, :, 5] > 0
    ends = z["remaining"][ix] < 32
    deaths = k.events()

    def dead(u):
        return forward(deaths, (100 * r.astype(np.int64) + u) * 10**7 + tick, "dead") <= 32

    victim = dead(j)
    shooter = dead(i)
    for u, death in ((i, shooter), (j, victim)):
        np.testing.assert_array_equal(~life[a, u] & ~ends, death & ~ends)
    active = ~ends & ~victim & ((~same) & life).any(1)
    hidden = active & ~(rays[a, 2, :, j] & ~same & life).any(1)
    strict = hidden & ~shooter
    lost = active & ~rays[a, 2, i, j] & ~shooter
    y = np.c_[hidden, strict, lost, victim, shooter, d.win.to_numpy()[r] == (j < 5)].astype(float)
    return d, r, tick, i, j, models, y, safe


def main():
    d, r, tick, i, j, models, y, safe = prepare()
    ids, inv = np.unique(r, return_inverse=True)
    scale = np.bincount(inv)[:, None]

    def average(v):
        out = np.zeros((len(ids), v.shape[1]))
        np.add.at(out, inv, v)
        return out / scale

    rows = []
    keys = ["all", "strict_break", "original", "victim_dead", "shooter_dead", "win"]
    print("population", len(r), len(ids), y.sum(0), average(y).mean(0))
    for name, p in zip(keys, average(y).mean(0), strict=True):
        rows.append(dict(panel="observed", scope="round", n=len(ids), episodes=len(r), endpoint=name, one=p))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        losses = {}
        for name, x in models.items():
            if split != "strict" and name in ("base", "pair", "reverse"):
                continue
            pred = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x, tr)
                coef = np.stack([m.logistic(train, target, penalty=60) for target in y[tr].T], 1)
                pred[te] = m.expit(st(x[te]) @ coef)
            losses[name] = average((y - pred) ** 2)
            print(split, name, losses[name].mean(0).round(6))
            if name in ("now", "full", "geo"):
                for cut in (0.25, 0.40, 0.50, 0.60):
                    p = pred[:, 0]
                    a = np.flatnonzero(p >= cut)
                    a = a[np.lexsort((-p[a], tick[a], r[a]))]
                    a = a[np.unique(r[a], return_index=True)[1]]
                    if not len(a):
                        continue
                    hit = a[y[a, 0] > 0]
                    miss = a[y[a, 0] == 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="first",
                            design=name,
                            cut=cut,
                            n=len(a),
                            eligible=len(ids),
                            hits=len(hit),
                            one=p[a].mean(),
                            two=y[a, 0].mean(),
                            victim_deaths=y[a, 3].sum(),
                            shooter_deaths=y[a, 4].sum(),
                        )
                    )
                    if split == "strict" and cut == 0.50 and name == "full":
                        for q in list(hit[:2]) + list(miss[:2]):
                            print(
                                "example",
                                d.iloc[r[q]].demo,
                                d.iloc[r[q]]["round"],
                                tick[q],
                                g.slot(i[q]),
                                g.slot(j[q]),
                                safe[q],
                                p[q],
                                y[q],
                            )
        for a, b in (
            ("base", "now"),
            ("now", "history"),
            ("now", "full"),
            ("history", "full"),
            ("room", "geo"),
            ("pair", "geo"),
            ("geo", "full"),
            ("wrong", "full"),
            ("reverse", "full"),
        ):
            if a in losses:
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    "round",
                    a + "_vs_" + b,
                    keys,
                    losses[a],
                    losses[b],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidcover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
