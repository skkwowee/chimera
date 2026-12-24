"""Development-only per-player motion following a gunshot after 32 ticks without gunfire."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, fit, folds
from crocoiteeuclaseheddlefield16 import axis, unit
from crocoiteeuclasesateentime16 import OUT, compare
from fuseclock16 import rounds
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def sample(d, n):
    index = dict(zip(n["r"], range(len(n["r"])), strict=True))
    records = []
    for r, start, _, x, e in rounds(d):
        if r not in index:
            continue
        gun = e[:, :, 4]
        for t in np.flatnonzero(gun.sum(1) == 1):
            if t < 32 or gun[t - 32 : t].any():
                continue
            v = gun[t].argmax()
            alive = x[t, :, 0] > 0
            if not alive[v]:
                continue
            frames = np.zeros((6, 10, 8), "f")
            times = t + np.array([-32, -16, 0, 16, 32, 64])
            frames[times < len(x)] = x[times[times < len(x)], :, :8]
            for u in np.flatnonzero(alive & (np.arange(10) // 5 != v // 5)):
                records.append((index[r], t + start, u, v, frames, e[t - 32 : t, :, 6].any(0)))
    return map(np.array, zip(*records, strict=True))


def geometry(d, r, f, u, v):
    eye = f[:, :, 2:5].copy()
    eye[:, :, 2] += 64 - 18 * f[:, :, 7]
    body = eye.copy()
    body[:, :, 2] -= 19 - 4 * f[:, :, 7]
    j = np.arange(len(u))
    wall = np.zeros(len(j), bool)
    for name, h in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = eye[h, u[h]]
        wall[h] = clear(scene, origin, eye[h, v[h]]) | clear(scene, origin, body[h, v[h]])
        del scene, mesh, tri
    return wall


def main():
    b, d, src, n, _ = data()
    i, t, u, v, x, steps = sample(d, n)
    r = n["r"][i]
    j = np.arange(len(i))
    f = x[:, 2]
    pos = f[j, u, 2:5]
    gap = f[j, v, 2:5] - pos
    direction = unit(gap)
    wall = geometry(d, r, f, u, v)
    gaze = axis(f)

    def dot(z):
        return (z * direction).sum(1)

    alive = f[:, :, 0] > 0
    count = alive.reshape(-1, 2, 5).sum(2)
    base = np.c_[count, u // 5, np.log1p(np.linalg.norm(gap, axis=1)), wall, dot(gaze[j, u]), -dot(gaze[j, v])]

    def motion(k):
        delta = (x[j, k + 1, u, 2:5] - x[j, k, u, 2:5]) / 50
        return np.c_[np.linalg.norm(delta, axis=1), dot(delta), np.abs(dot(delta))]

    m = motion(1)
    starts = np.r_[0, np.flatnonzero((np.diff(r) != 0) | (np.diff(t) != 0)) + 1]
    alt = j + 1
    alt[np.r_[starts[1:] - 1, len(j) - 1]] = starts
    assert (t[alt] == t).all() and (r[alt] == r).all()
    models = dict(
        state=base,
        move=np.c_[base, m],
        prior=np.c_[base, motion(0)],
        peer=np.c_[base, m[alt]],
        steps=np.c_[base, m, steps[j, u], steps[j, v]],
    )
    print("bursts players rounds", len(starts), len(i), len(np.unique(r)))
    rows = []
    for h in [4, 5]:
        valid = x[j, h, u, 0] > 0
        distance = dot(x[j, h, u, 2:5] - pos)
        targets = dict(advance=valid & (distance >= 40), withdraw=valid & (distance <= -40), alive=valid)
        print(h, [y.sum() for y in targets.values()])
        for k, tr, te in folds(b, src):
            assert not tr[te[i], i].any()
            w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
            vals = {
                name: np.stack([(fit(design, y, w, te[i]) - y) ** 2 for y in targets.values()], 1)
                for name, design in models.items()
            }
            if k == "strict_" and h == 5:
                p = fit(models["move"], targets["advance"], w, te[i])
                score = p >= 0.7
                hit = targets["advance"]
                print("alert", score.sum(), hit[score].sum(), p[score].mean())
                for group in [score & hit, score & ~hit & valid]:
                    if group.any():
                        row = np.argmax(np.where(group, p, -1))
                        print("example", r[row], t[row], u[row], v[row], p[row], distance[row])
            for scope, take in dict(all=i >= 0, multi=alt != j, blocked=~wall).items():
                compare(
                    rows,
                    d,
                    r,
                    take,
                    0,
                    str([32, 64][h - 4]) + scope,
                    k[:-1],
                    vals,
                    [("move", name) for name in ("state", "prior", "peer")] + [("steps", "move")],
                    list(targets),
                )
            print(k, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixburst.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
