"""Can a short sidestep restore a lost static line? Observational probe.

At a blocked +32 pause shift each player alone along either lateral
direction relative to the duel axis. Check the waist path and cast
four new rays. No claim of walkability, remaining speed or player intent.
Prospective target is visibility at a later sampled tick or new damage.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from pressmatch16 import compare
from refugefight16 import risk
from refugegrid16 import read
from refugeline16 import actors, lines, rays
from refugemodel16 import features, forecast
from sight16 import TriangleMesh, clear, rtcore_scene
from volleyfirst16 import folds


def probe(d, z, u, k):
    a, b = [x[u, k] for x in actors(z)]
    out = np.zeros((len(u), 2, 3, 2), bool)
    for name, ix in d.iloc[z["r"][u]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        s, v = a[ix], b[ix]
        delta = s[:, :2] - v[:, :2]
        side = np.c_[-delta[:, 1], delta[:, 0]]
        side /= np.linalg.norm(side, axis=1, keepdims=True).clip(min=1)
        for m, x in enumerate([s, v]):
            start = x[:, :3].copy()
            start[:, 2] += 32
            for j, dist in enumerate([24, 48, 96]):
                for h, sign in enumerate([-1, 1]):
                    y = x.copy()
                    y[:, :2] += sign * dist * side
                    stop = y[:, :3].copy()
                    stop[:, 2] += 32
                    path = clear(scene, start, stop)
                    view = rays(scene, s, y) if m else rays(scene, y, v)
                    out[ix, m, j, h] = path & (view > 0)
        del mesh, scene, tri
    return out


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = read()
    f = lines()
    t = risk(z, f, 32)
    take = t["state"] > 0
    u = t["ix"][take]
    r = z["r"][u]
    x = features(z, f, t)["full"][take]
    reach = probe(d, z, u, t["k"])
    add = reach.any(3).reshape(len(x), -1)
    x1 = np.column_stack([x, add])
    damage = np.minimum(t["repeat"][take], t["reply"][take])
    y = dict(
        contact=t["contact"][take] <= 128,
        damage=damage <= 128,
        delayed=(damage >= 32) & (damage <= 128),
        win=d.win.to_numpy()[r] == (z["j"][u] < 5),
    )
    rows = []
    for name, target in y.items():
        for j, dist in enumerate([24, 48, 96]):
            yes = reach[:, :, j].any((1, 2))
            rows.append(
                dict(
                    split="rates",
                    task=name,
                    distance=dist,
                    n=yes.sum(),
                    rate=target[yes].mean(),
                    other=(~yes).sum(),
                    other_rate=target[~yes].mean(),
                )
            )
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        for task, target in y.items():
            p = np.full(len(x), np.nan)
            q = p.copy()
            for a, b in groups:
                p[b] = forecast(x, target, a, b)
                q[b] = forecast(x1, target, a, b)
            np.testing.assert_array_equal(np.isfinite(p + q), use)
            row = compare(d.iloc[r[use]], target[use], p[use], q[use], np.ones(use.sum()) / use.sum())
            rows.append(dict(split=split, task=task, **row))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "refugemargin.csv", index=False)
    print(table.query("split=='strict' or distance==48").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
