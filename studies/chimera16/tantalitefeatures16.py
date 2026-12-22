"""Tantalite. Can the enemy cross a pre-aimed line?

Probe the nearest opening in each lateral direction with only one
player moving. For both players estimate aim at those projected
openings and movement toward versus away from the opening. Compare
against Smithsonite Path, adding proximity, projection of aim, and
the approach history separately. The last three 250 ms poses suffice.
Only the new approach block is altered for the motion controls.
Sight, hearing and decision making are unknown. Spectator review.
"""

import numpy as np
import torch
from aragonitefeatures16 import norm, rotate
from smithsonitebank16 import REV, A, B
from smithsonitefeatures16 import BASE, pack, support
from smithsonitefeatures16 import features as prior


def lateral(z):
    x, p, o = z["x"][:, :3].transpose(1, 0, 2, 3)
    dist = z["margin"].astype("f")
    row = np.arange(len(x))[:, None]
    head = x[:, :, :3].copy()
    head[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    delta = head[:, B] - head[:, A]
    axis = np.stack([-delta[:, :, 1], delta[:, :, 0], np.zeros_like(delta[:, :, 0])], -1)
    axis /= norm(axis).clip(1)[..., None]
    axis = axis[:, :, None, :] * np.array([-1.0, 1.0], "f")[:, None]
    close = np.where(dist != 255, np.exp(-dist / 76), 0)
    d = close[:, :, :, 0]
    g = close[:, :, :, 1]
    # For a -> b, d is when b moves, e is when a moves.
    e = g[:, REV]
    near = np.maximum(d.max(2), e.max(2))
    margin = np.concatenate(
        [
            pack(near),
            pack(d.max(2)),
            pack(e.max(2)),
            pack(d.min(2)),
            pack(np.maximum(d - g, 0).max(2)),
            pack(np.maximum(e - d[:, REV], 0).max(2)),
            support(near),
        ],
        2,
    )
    yield "margin", margin

    def facing(y):
        yaw, pitch = np.deg2rad(y[:, :, 3:5]).transpose(2, 0, 1)
        return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

    def line(y):
        face = facing(y)[:, A, None]
        step = axis * dist[:, :, :, 0, None]
        move = (axis * dist[:, :, :, 1, None])[:, REV]

        def hit(shift):
            def aim(point):
                vec = point[:, :, None, :] - head[:, A, None] + shift
                cos = (face * vec).sum(-1) / norm(vec).clip(1)
                return np.degrees(np.arccos(cos.clip(-1, 1)))

            return np.minimum(aim(chest[:, B]), aim(head[:, B]))

        return hit(step), hit(-move)

    aim, walk = line(x)
    loaded = (x[:, A, 8] > 0) & (x[:, A, 9] == 0) & (x[:, A, 14] <= 0)
    for key, (u, v) in [("orient", (aim, walk)), ("stale", line(p))]:

        def peak(t, u=u, v=v):
            return np.maximum((d * np.exp(-u / t)).max(2), (e * np.exp(-v / t)).max(2))

        scope = peak(5) * loaded
        yield (
            key,
            np.concatenate(
                [
                    pack(peak(20)),
                    pack(peak(2)),
                    pack(scope),
                    support(scope),
                    pack((d * np.exp(-u / 7)).max(2)),
                    pack((e * np.exp(-v / 7)).max(2)),
                ],
                2,
            ),
        )

    def along(v):
        return ((axis * v[:, B, None]).sum(-1) / 46).clip(-1.0, 1.0)

    v = x[:, :, :3] - p[:, :, :3]
    earlier = p[:, :, :3] - o[:, :, :3]
    now = along(v)
    before = along(earlier)
    other = rotate(z["live"])
    for k, a, b in [
        ("inbound", now, before),
        ("opposite", -now, -before),
        ("swapped", along(v[row, other]), along(earlier[row, other])),
        ("delay", before, before),
    ]:

        def pace(w):
            return np.stack([(w * d).max(2), (w[:, REV] * e).max(2)], 2)

        into = pace(a.clip(0))
        out = pace((-a).clip(0))
        brake = pace(b.clip(0) * (1 - np.abs(a)))
        swing = pace((-b).clip(0) * a.clip(0))
        terms = np.concatenate([into, out, brake, swing], 2)
        yield k, np.concatenate([terms, terms[:, REV]], 2)


def features(z):
    yield from prior(z)
    frames = []
    for j in range(0, len(z["r"]), 2048):
        frames.append(dict(lateral({k: z[k][j : j + 2048] for k in ("x", "live", "margin")})))
    for k in frames[0]:
        v = np.concatenate([f[k] for f in frames])
        assert np.isfinite(v).all()
        yield k, v


def design(f, k):
    def pick(n):
        if n == "gaze" and k == "rewind":
            return f["prior"]
        if n == "reports" and k == "mute":
            return torch.zeros_like(f[n])
        if n == "reports" and k == "ear":
            return f["ear"]
        if n == "action" and k == "wrong":
            return f["wrong"]
        return f[n]

    extra = [
        f["margin"],
        f["stale" if k == "stale" else "orient"],
        f[k if k in ("swapped", "opposite", "delay") else "inbound"],
    ]
    if k in ("path", "distance", "hold"):
        extra[2] = torch.zeros_like(extra[2])
    if k in ("path", "distance"):
        extra[1] = torch.zeros_like(extra[1])
    if k == "path":
        extra[0] = torch.zeros_like(extra[0])
    return torch.cat([*(pick(a) for a in BASE), f["front"], f["fan"], f["path"], *extra], 2)
