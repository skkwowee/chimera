"""Descriptive new static lanes with and without a recent opposing footstep.

From fixed enemy eyes, test observed future torso positions vs continuing
or turning 45 degrees. Exclude obstructed alternatives. No smoke, FOV,
listener receipt or bullet penetration claims. Linked survivors only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene

OUT = Path("outputs/chimera16")


def observations(d, h):
    keys = ["series", "demo", "round", "seconds"]
    nxt = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds + 5).set_index(keys).index)
    live = h[:, -1, :, 5] > 0
    v = h[:, -1, :, :3] - h[:, -2, :, :3]
    v[..., 2] = 0
    speed = np.linalg.norm(v, axis=2)
    r, i = np.where((nxt[:, None] >= 0) & live & (speed >= 30) & (h[nxt, 8, :, 5] > 0))
    np.testing.assert_array_equal(h[nxt[r], 6, i], h[r, -1, i])
    j = (1 - i[:, None] // 5) * 5 + np.arange(5)
    rr = r[:, None]
    enemy = live[rr, j]
    x = h[r, -1, i]
    a = h[rr, -1, j]
    steps = np.load(OUT / "demosound-local.npz")["events"][: len(d), -2:, :, 1]
    sound = steps[rr, :, j]
    lag = sound[..., 1, None] / 32
    dst = h[r, -3:, i, :3]
    pos = dst[:, None, 1:] * (1 - lag) + dst[:, None, :-1] * lag
    emitted = (sound[..., 0] > 0) & enemy[..., None]
    heard = (emitted & (np.linalg.norm(pos - sound[..., 3:], axis=3) <= sound[..., 2])).any(2)
    dist = np.linalg.norm(x[:, None, :3] - a[..., :3], axis=2)
    start = x[:, :3].copy()
    eye = a[..., :3].copy()
    eye[..., 2] += 64 - 18 * a[..., 11]
    body = start.copy()
    body[:, 2] += 45 - 14 * x[:, 11]
    head = start.copy()
    head[:, 2] += 64 - 18 * x[:, 11]
    step = v[r, i] * np.minimum(1, 125 / speed[r, i, None])
    perp = step[:, [1, 0, 2]].copy()
    perp[:, 0] *= -1
    paths = np.stack([step, (step + perp) * 0.70710678, (step - perp) * 0.70710678], 1)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[rr, j * 5 + i[:, None] % 5, 0, :2, 0]
    base = grid[:, :, 0, 0]
    observed = np.zeros((len(r), 5, 2), bool)
    available = np.ones((len(r), 3, 2), bool)
    for name, ids in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        p, b = np.where(enemy[ids])
        u = ids[p]
        np.testing.assert_array_equal(clear(scene, eye[u, b], body[u]), base[u, b])
        for k in range(2):
            future = h[nxt[r[u]], 7 + k, i[u]]
            point = future[:, :3].copy()
            point[:, 2] += 45 - 14 * future[:, 11]
            observed[u, b, k] = clear(scene, eye[u, b], point)
            for origin in (body, head):
                old = origin[ids, None] + k * paths[ids]
                new = old + paths[ids]
                available[ids, :, k] &= clear(scene, old.reshape(-1, 3), new.reshape(-1, 3)).reshape(-1, 3)
        del mesh, scene, tri
    out = []
    for k in [1, 2]:
        ok = available[:, :, :k].all(2)
        opens = grid[:, :, :k, 1:].any(2) & ~base[:, :, None]
        cost = opens.any(1)
        use = (cost & ok).any(1) & (~cost & ok).any(1)
        threat = (opens & ok[:, None]).any(2)
        real = observed[:, :, :k].any(2) & ~base & enemy
        move = np.linalg.norm(h[nxt[r], 6 + k, i, :2] - x[:, :2], axis=1)
        f = pd.DataFrame(
            dict(
                series=d.series.to_numpy()[r],
                map=d["map"].to_numpy()[r],
                window=r,
                side=i // 5,
                seconds=k / 2,
                speed=speed[r, i] * 2,
                nearest=np.where(threat, dist, np.inf).min(1),
                existing=base.sum(1),
                risky=(cost & ok).sum(1),
                options=ok.sum(1),
                straight=(cost & ok)[:, 0],
                open=real.any(1),
                specific=(real & threat).any(1),
                step=(heard & threat).any(1),
                other=heard.any(1),
                emitted=(emitted.any(2) & threat).any(1),
                stop=move < 20,
                travel=move,
            )
        )
        out.append(f[use])
    return pd.concat(out, ignore_index=True)


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    f = observations(d, np.load(base / "history.npy", mmap_mode="r"))
    rows = []
    for sec, g in f.groupby("seconds"):
        for label, yes, no in [("threat", g.step, ~g.emitted), ("any", g.other, ~g.other)]:
            pairs = []
            for _, part in g.groupby(["map", "side", "straight"]):
                a, b = part[yes.loc[part.index]], part[no.loc[part.index]]

                def gap(col, a=a, b=b):
                    return abs(a[col].to_numpy()[:, None] - b[col].to_numpy())

                valid = (gap("nearest") <= 200) & (gap("speed") <= 50) & (gap("existing") == 0) & (gap("window") != 0)
                u, v = np.where(valid)
                cost = gap("nearest") / 200 + gap("speed") / 50 + gap("options") + gap("risky")
                used = set()
                for m in np.argsort(cost[u, v]):
                    left, right = a.index[u[m]], b.index[v[m]]
                    if left not in used and right not in used:
                        pairs.append((left, right))
                        used.update([left, right])
            left, right = np.array(pairs, dtype=int).reshape(-1, 2).T
            for group, x in dict(
                step=g[yes], control=g[no], matched_step=g.loc[left], matched_control=g.loc[right]
            ).items():
                rows.append(
                    dict(
                        seconds=sec,
                        scope=label,
                        group=group,
                        links=len(x),
                        windows=x.window.nunique(),
                        opened=x.open.sum(),
                        rate=x.open.mean(),
                        specific=x.specific.mean(),
                        stopped=x.stop.mean(),
                        travel=x.travel.mean(),
                        speed=x.speed.mean(),
                        distance=x.nearest.mean(),
                        options=x.options.mean(),
                        risky=x.risky.mean(),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "steplane.csv", index=False)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
