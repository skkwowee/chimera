"""Aragonite. A directed matchup for each of fifty potential kills.

Actor and target inputs use the same ordering. Action, alignment,
and movement are measured from the past only. Support pools across
live third parties, excluding the named pair. Sound reports associate
a recorded step or shot with a listener inside a fixed radius. Mask
ambiguous friendly reports, use the older pose for the oldest bin.
No claim of audibility or attention. Hidden information is restricted
to offline spectator review.
"""

import numpy as np
from competition16 import degrees
from gapfresh16 import rotate

A = np.repeat(np.arange(10), 5)
B = (1 - A // 5) * 5 + np.arange(50) % 5


def norm(x):
    return np.linalg.norm(x, axis=-1)


def sound(z, x):
    j = np.arange(10)
    same = j[:, None] // 5 == j // 5
    now = np.deg2rad(x[:, 0, :, 3])
    a = []
    for h in range(4):
        u = x[:, h]
        live = u[:, :, 5] > 0
        rel = u[:, None, :, :3] - u[:, :, None, :3]
        d = norm(rel)
        angle = np.arctan2(rel[..., 1], rel[..., 0])
        current = np.cos(angle - now[:, :, None])
        earlier = np.cos(angle - np.deg2rad(u[:, :, None, 3]))
        for c, radius in enumerate((1100, 2000)):
            report = z["emit"][:, h, c]
            pulse = (d < radius) & report[:, None] & live[:, None] & live[:, :, None]
            cue = pulse & ~same & ~(pulse & same & ~np.eye(10, dtype=bool)).any(-1, keepdims=True)
            a.append(np.stack([cue, cue * current, cue * (current - earlier)], -1))
    return np.stack(a, 1).reshape(len(x), 4, 2, 10, 10, 3)


def gather(z):
    x = z["x"]
    cur = x[:, 0]
    live = z["live"]
    item = z["kit"]
    hp = cur[:, :, 5] / 100
    s = np.arange(10)
    row = np.arange(len(x))[:, None]
    alt = rotate(live)
    seen = z["seen"][:, 0]
    raw = degrees(cur)
    older = degrees(x[:, 1])
    shift = cur[:, :, :3] - x[:, 1, :, :3]
    speed = norm(shift)
    gate = live[:, :, None] & live[:, None] & (s[:, None] // 5 != s // 5)
    d = norm(cur[:, :, None, :3] - cur[:, None, :, :3])
    after = cur[:, :, :3] + shift
    before = cur[:, :, :3] - shift
    good = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] == 0)
    age = z["activity"]
    ammo = cur[:, :, 8]
    fast = np.exp(-age[:, :, 0] / 9)
    dist = z["dist"].min(2)
    near = np.exp(-dist[:, 0] / 600)
    side = live.reshape(-1, 2, 5).sum(2)
    total = side[:, s // 5]
    sidehp = (hp * live).reshape(-1, 2, 5).sum(2)
    context = np.stack(
        [
            np.broadcast_to(s < 5, hp.shape),
            total / 4,
            total == 1,
            sidehp[:, s // 5] / 4,
            hp,
            hp < 0.34,
            cur[:, :, 6] / 100,
            cur[:, :, 7] / 4500,
            ammo > 0,
            (ammo < 4) & (ammo > 0),
            cur[:, :, 9],
            cur[:, :, 10],
            cur[:, :, 11],
            cur[:, :, 14] > 0,
            item[:, :, 0],
            item[:, :, 12] == 3,
            item[:, :, 12] == 4,
            item[:, :, 12] == 5,
            item[:, :, 12] == 2,
            near,
        ],
        2,
    )
    action = np.stack(
        [
            fast,
            np.exp(-age[:, :, 1] / 16),
            np.exp(-age[:, :, 2] / 16),
            np.exp(-age[:, :, 3] / 48),
            z["counter"],
            z["i"][:, None] == s,
            z["j"][:, None] == s,
        ],
        2,
    )
    move = np.stack([speed / 55, (dist[:, 1] - dist[:, 0]) / 120, shift[:, :, 2] / 32], 2)
    recent = np.exp(-z["last_hit"] / 12)
    forward = norm(after[:, :, None] - after[:, None])
    reverse = norm(before[:, :, None] - before[:, None])
    audio = sound(z, x)
    out = {}

    def push(name, *a):
        out[name] = np.concatenate(a, 2).clip(-4, 4).astype("f")

    def pair(u):
        return np.concatenate([u[:, A], u[:, B]], 2)

    def edge(m):
        return m[:, A, B]

    def both(m):
        return np.stack([m[:, A, B], m[:, B, A]], -1)

    push(
        "state",
        pair(context),
        np.stack(
            [
                edge(d) / 1800,
                np.exp(-edge(d) / 400),
                edge(seen),
                np.broadcast_to(z["age"][:, None] / 128, (len(x), 50)),
            ],
            2,
        ),
    )
    push("action", pair(action), both(recent))
    push("wrong", pair(action[row, alt]), both(recent[row, alt]))
    for k, angle, line in [("gaze", raw, seen), ("lag", older, z["seen"][:, 1])]:
        terms = [
            np.exp(-angle / 45),
            np.exp(-angle / 8),
            np.exp(-angle / 2),
            np.exp(-angle / 9) * line * good[:, :, None],
        ]
        push(k, *(both(t) for t in terms))
    # Other allies and enemies aiming at either duelist.
    press = np.exp(-raw / 10) * gate * good[:, :, None]
    ready = press * seen

    def others(u):
        return np.maximum(u.sum(1)[:, B] - u[:, A, B], 0)

    push(
        "cover",
        *(
            np.stack([others(t), np.maximum(t.sum(1)[:, A] - t[:, B, A], 0)], 2)
            for t in (press, ready, seen * gate, np.exp(-d / 450) * gate)
        ),
    )
    for tag, f, v in [("move", forward, move), ("reverse", reverse, -move)]:
        push(tag, pair(v), np.stack([edge(d - f) / 95, edge(np.exp(-f / 400))], 2))

    def ear(y):
        parts = []
        for c in range(2):
            a = y[:, :, c]
            cue = a[..., 0].max(1)
            face = a[..., 1].max(1)
            turn = a[..., 2].max(1)
            parts.extend([both(cue), both(face), both(turn)])
        return np.concatenate(parts, -1)

    push("reports", ear(audio[:, :2]))
    push("old", ear(audio[:, 2:]))
    shuffled = np.take_along_axis(audio[:, :2], alt[:, None, None, :, None, None], axis=3)
    push("ear", ear(shuffled))
    return out


def blocks(z):
    take = ("x", "live", "kit", "seen", "activity", "dist", "counter", "i", "j", "last_hit", "age", "emit")
    units = []
    for start in range(0, len(z["x"]), 3072):
        units.append(gather({k: z[k][start : start + 3072] for k in take}))
    for key in units[0]:
        a = np.concatenate([u[key] for u in units], 0)
        assert np.isfinite(a).all()
        yield key, a
