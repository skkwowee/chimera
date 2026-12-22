"""Smithsonite. Project directed exposure and label next encounters.

Aragonite's 41,200 development readings at impact, +1 and +2 s.
Only +2 s is scored. Static rays from eye to head or torso, screened
by smoke at the reading. Freeze posture and facing. Horizontal motions
are clipped at 250 units/s and discarded on collision at the eye or
chest. Alternate motions are probes of the map, not simulated actions.
No future pose, death or smoke state enters the projection grid.

Labels use the first positive opposing gun HP event in 128 ticks.
Different recipients on one tick count as no unique recipient, as in
Phosgenite. For two sources on one recipient split credit equally.
The first unique gun kill and a return trade use Aragonite's rules.
Future open lines measured in the demo at +0.5 and +1 s are auxiliary
targets only. Death or an ended round closes the line.
"""

import time
from pathlib import Path

import numpy as np
from aragonitebank16 import OUT, development, history, sight, window
from aragonitebank16 import read as source
from aragonitefeatures16 import A, B, norm, rotate
from phosgenitecue16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene, target

FILE = OUT / "smithsonitebank-exposure-local.npz"
KEYS = ("short", "front", "long", "fast", "shooter", "victim", "reverse", "shift", "lag", "fan_a", "fan_b", "veil")
REV = B * 5 + A % 5


def read():
    z = source()
    # Lag in this projection grid means movement from the preceding interval.
    z["kill_lag"] = z.pop("lag")
    with np.load(FILE) as f:
        for k in ("r", "tick", "age"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def speed(delta):
    d = delta[:, :, :3].copy()
    d[:, :, 2] = 0
    return d * 62.5 / norm(d).clip(62.5)[:, :, None]


def project(z, frame):
    smoke = clouds(frame)
    x, old, earlier = z["x"][:, :3].transpose(1, 0, 2, 3)
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    moving = speed(x - old)
    stale = speed(old - earlier)
    live = z["live"]
    swapped = moving[np.arange(len(x))[:, None], rotate(live)]
    valid = live[:, A] & live[:, B]
    out = {k: np.zeros_like(valid) for k in KEYS}
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        p, e = np.where(valid[idx])
        r = idx[p]
        a, b = A[e], B[e]
        q, u = np.where(live[idx])
        j = idx[q]

        def push(h, c, v, scene=scene):
            ok = norm(v) > 1
            t = np.flatnonzero(ok)
            ok[t] = clear(scene, h[t], h[t] + v[t]) & clear(scene, c[t], c[t] + v[t])
            return v * ok[:, None]

        def check(h, c, t, scene=scene, r=r):
            opened = clear(scene, h, c) | clear(scene, h, t)
            hit = opened & obscured(smoke, r, h, c)
            return opened & ~hit, hit

        for key, v, ratio in [
            ("short", moving, 1),
            ("front", moving, 2),
            ("long", moving, 3),
            ("fast", moving, 0.5),
            ("reverse", moving, -2),
            ("shift", swapped, 2),
            ("lag", stale, 2),
        ]:
            d = np.zeros_like(head[idx])
            d[q, u] = push(head[j, u], chest[j, u], ratio * v[j, u])
            x1 = head[r, a] + d[p, a]
            x2 = chest[r, b] + d[p, b]
            x3 = head[r, b] + d[p, b]
            opened, screen = check(x1, x2, x3)
            out[key][r, e] = opened
            if key == "front":
                out["veil"][r, e] = screen
                out["shooter"][r, e] = check(x1, chest[r, b], head[r, b])[0]
                out["victim"][r, e] = check(head[r, a], x2, x3)[0]
        span = chest[r, b] - chest[r, a]
        side = np.c_[span[:, 1], -span[:, 0], np.zeros(len(r), "f")]
        side *= 96 / norm(side).clip(1)[:, None]
        for v in (side, -side):
            t = push(head[r, b], chest[r, b], v)
            out["fan_b"][r, e] |= check(head[r, a], chest[r, b] + t, head[r, b] + t)[0]
            t = push(head[r, a], chest[r, a], v)
            out["fan_a"][r, e] |= check(head[r, a] + t, chest[r, b], head[r, b])[0]
        del mesh, scene, tri
        print(name, len(r), flush=True)
    return out


def labels(z, frame):
    t = target(z)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    r, ev = window(e, z["r"], z["tick"], 128)
    _, tick, a, b, gun, kind, dmg = ev.T
    v = (
        (kind == 0)
        & (gun == 1)
        & (dmg > 0)
        & (a >= 0)
        & (b >= 0)
        & (a // 5 != b // 5)
        & (tick - z["tick"][r] == t["lead"][r])
    )
    v &= t["hit"][r, b]
    edge = np.zeros((len(frame), 50), "f")
    edge[r[v], a[v] * 5 + b[v] % 5] = 1
    count = edge.sum(1)
    edge /= count[:, None].clip(1)
    assert not (edge[~(z["live"][:, A] & z["live"][:, B])] > 0).any()
    np.testing.assert_allclose(np.stack([edge[:, j == B].sum(1) for j in range(10)], 1), t["hit"])
    print("hits, ties, multi", t["hit"].sum(), t["tie"].sum(), (count > 1).sum(), flush=True)
    b = history()
    views = []
    for dt in (32, 64):
        ages = z["age"] + dt
        j = np.searchsorted(b["off"], ages)
        np.testing.assert_array_equal(ages, b["off"][j])
        future = b["x"][z["ix"], j]
        frame = frame.assign(seconds=z["sec"] + dt / 64)
        view = sight(dict(frame=frame, cur=future, live=future[:, :, 5] > 0))
        views.append(view[:, A, B])
        print("future", dt, views[-1].sum(), flush=True)
    return dict(edge=edge, views=np.stack(views, 2), **t)


def main():
    start = time.monotonic()
    z = source()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = z["sec"]
    inputs = project(z, frame)
    print("projection", round(time.monotonic() - start, 2), flush=True)
    outcomes = labels(z, frame)
    np.savez_compressed(FILE, **{k: z[k] for k in ("r", "tick", "age")}, **inputs, **outcomes)
    print("total", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
