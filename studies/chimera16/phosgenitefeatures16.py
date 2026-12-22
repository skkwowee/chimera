"""Phosgenite. Four potential helpers for every live shooter and victim.

Inputs are fixed at the forecast clock. A helper's distance to the
victim, separation at the shooter's location, readiness, recent fire,
directed pressure and plausible reports are all spectator estimates.
Rays use sampled smoke and static obstacles. Reported flash duration
is a flag only. No event label or later reading is used. Each control
changes only the named feature block. Wrong rotates activity among
living candidates, Ear does so for their sound features.
"""

import numpy as np
from aragonitefeatures16 import degrees, norm, sound
from phosgenitebank16 import A, B, C

PART = ("state", "geometry", "gaze", "action", "motion", "reports")


def movement(p, dx, a, b, c, r):
    u = p[r, c]
    v = p[r, a]
    w = p[r, b]
    x = dx[r, c]
    y = dx[r, a]
    z = dx[r, b]
    return np.stack(
        [
            norm(x) / 60,
            norm(y) / 60,
            norm(z) / 60,
            (norm(u - v) - norm(u + x - v - y)) / 100,
            (norm(u - w) - norm(u + x - w - z)) / 100,
            (norm(w - v) - norm(w + z - v - y)) / 100,
        ],
        -1,
    )


def build(z, g):
    x = z["x"]
    cur = x[:, 0]
    prev = x[:, 1]
    live = z["live"]
    kit = z["kit"]
    row = g["row"]
    e = g["edge"]
    a = np.repeat(A[e, None], 4, 1)
    b = np.repeat(B[e, None], 4, 1)
    c = C[e]
    r = row[:, None]
    use = live[r, c]
    ok = live[:, None, :] & live[:, :, None]
    side = np.arange(10) // 5
    mask = ok & (side[:, None] != side)
    p = cur[:, :, :3]
    hp = cur[:, :, 5] / 100
    total = live.reshape(-1, 2, 5).sum(2)[:, side]
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] == 0)
    near = np.exp(-z["dist"][:, 0].min(1) / 650)
    base = np.stack(
        [
            hp,
            cur[:, :, 6] / 100,
            cur[:, :, 7] / 4800,
            cur[:, :, 8] > 0,
            cur[:, :, 9],
            cur[:, :, 10],
            cur[:, :, 14] > 0,
            kit[:, :, 0],
            kit[:, :, 12] == 4,
            kit[:, :, 12] == 5,
            near,
            total / 4,
        ],
        2,
    )

    def close(v):
        return np.stack([np.exp(-v / 350), np.exp(-v / 1200)], -1)

    out = {}

    def put(name, *items):
        u = np.concatenate(items, 2).astype("f")
        assert np.isfinite(u).all()
        out[name] = u.clip(-4, 4) * use[..., None]

    pair = norm(p[r, a] - p[r, b])
    put(
        "state",
        base[r, a],
        base[r, b],
        base[r, c],
        close(pair),
        np.stack([a < 5, np.broadcast_to(z["age"][r] / 128, a.shape)], -1),
    )
    d = p[r, b] - p[r, a]
    v = p[r, c] - p[r, a]
    f = p[r, c] - p[r, b]
    angle = (v * d).sum(2) / (norm(v) * norm(d)).clip(1)
    cover = (norm(f) < 200) & (angle > 0.94)
    put("geometry", close(norm(f)), close(norm(v)), np.stack([angle, cover, v[:, :, 2] / 160, f[:, :, 2] / 160], 2))
    for name, m in [("gaze", 0), ("lag", 1)]:
        aim = degrees(x[:, m])
        clear = z["seen"][:, m]
        focus = np.exp(-aim / 10)
        danger = focus * mask * clear * ready[:, :, None]
        pressure = danger.sum(2)
        incoming = danger.sum(1)
        values = []
        for src, dst in ((a, b), (a, c), (c, a)):
            theta = aim[r, src, dst]
            values.extend([np.exp(-theta / 35), focus[r, src, dst], clear[r, src, dst], danger[r, src, dst]])
        values.extend(
            [
                pressure[r, a],
                pressure[r, c],
                incoming[r, c],
                incoming[r, a],
                pressure[r, c] - danger[r, c, a],
                incoming[r, c] - danger[r, a, c],
            ]
        )
        put(name, np.stack(values, -1))
    hist = np.exp(-z["activity"] / np.array([10, 16, 18, 56]))
    tag = np.stack([z["counter"], z["i"][:, None] == np.arange(10), z["j"][:, None] == np.arange(10)], 2)
    shoot = np.exp(-z["last_hit"] / 14)
    put(
        "action",
        hist[r, a],
        hist[r, b],
        hist[r, c],
        tag[r, c],
        np.stack([shoot[r, c, a], shoot[r, a, c], shoot[r, a, b]], 2),
    )
    for name, sign in [("motion", 1), ("back", -1)]:
        put(name, movement(p, sign * (p - prev[:, :, :3]), a, b, c, r))
    # Reuse the proxy on small consecutive slices to keep host memory bounded.
    for tag, sel in [("reports", slice(0, 2)), ("old", slice(2, 4))]:
        fields = []
        for start in range(0, len(x), 3072):
            h = slice(start, start + 3072)
            u = sound({"emit": z["emit"][h]}, x[h])[:, sel]
            fields.append(u.max(1).transpose(0, 2, 3, 1, 4).reshape(len(u), 10, 10, 6))
        obs = np.concatenate(fields)
        put(tag, obs[r, c, a], obs[r, a, c])
    # Cycle only through *other live* candidates. One possible helper stays fixed.
    slot = np.arange(4)
    peer = np.broadcast_to(slot, c.shape)
    for step in range(3, 0, -1):
        k = (slot + step) % 4
        peer = np.where(use & use[:, k], k, peer)
    for name, key in [("wrong", "action"), ("ear", "reports"), ("switch", "gaze")]:
        out[name] = out[key][np.arange(len(c))[:, None], peer]
        np.testing.assert_allclose(out[name].sum(1), out[key].sum(1), atol=3.0e-6)
    return out, use
