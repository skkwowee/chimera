"""Quiet focal and firing ally aim proxies at cutoff. No opponents or future inputs.

Compare bounded 3D sight directions 100..2000 units ahead, ignoring walls
and smoke. Wrong rotates facing among living nonfocal allies while holding
positions, crouch, fire and the focal orientation fixed. Neither proximity
nor converging rays demonstrates a common target, perception or intent.
"""

import numpy as np
from history16 import OUT


def axis(x):
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def dot(a, b):
    return (a * b).sum(1)


def closest(delta, u, v):
    """Minimum separation of u*s and delta+v*t for s,t in [100,2000]."""
    a, b, c = dot(delta, u), dot(delta, v), dot(u, v).clip(-1, 1)
    # Interior solution or either endpoint projected to the other segment.
    s = ((a - b * c) / (1 - c * c).clip(min=1e-12)).clip(100, 2000)
    choices = np.c_[s, np.full(len(a), 100), np.full(len(a), 2000), a + c * 100, a + c * 2000].clip(100, 2000)
    t = (choices * c[:, None] - b[:, None]).clip(100, 2000)
    gap = delta[:, None] + v[:, None] * t[..., None] - u[:, None] * choices[..., None]
    return np.linalg.norm(gap, axis=2).min(1)


def features(h, r, j):
    r, j = np.asarray(r, dtype=int), np.asarray(j, dtype=int)
    assert r.ndim == 1 and j.shape == r.shape and (h[r, -1, j, 5] > 0).all()
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    live = h[r[:, None], -1, mates, 5] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    a, k = np.where(fire & live)
    slot = mates[a, k]
    other = k.copy()
    for shift in (3, 2, 1):
        alt = (k + shift) % 4
        other = np.where(live[a, alt], alt, other)
    rotated = mates[a, other]
    assert np.array_equal(rotated == slot, live[a].sum(1) == 1)
    x = h[r[a], -1, j[a]].astype(float)
    y = h[r[a], -1, slot].astype(float)
    u = axis(x)
    delta = y[:, :3] - x[:, :3]
    delta[:, 2] -= 18 * (y[:, 11] - x[:, 11])
    distance = np.linalg.norm(delta, axis=1)
    near = np.exp(-distance / 500)
    forward = dot(delta, u)
    line = np.linalg.norm(delta - u * forward.clip(0, 2000)[:, None], axis=1)

    def pool(*values):
        out = np.zeros((len(r), len(values)), np.float32)
        np.maximum.at(out, a, np.column_stack(values))
        return out

    base = np.c_[
        (fire & live).sum(1), pool(near, np.exp(-line / 150), near * (forward >= 0), np.exp(-abs(delta[:, 2]) / 80))
    ]

    def add(v):
        gap = closest(delta, u, v)
        common = np.exp(-gap / 100)
        cosine = dot(u, v).clip(-1, 1)
        return np.c_[
            base,
            pool(
                common,
                common * near,
                common * (1 - cosine**2),
                near * (1 + cosine) / 2,
                np.exp(-gap / 40) * (gap < distance * 0.5),
            ),
        ]

    v = axis(y)
    cosine = dot(u, v).clip(-1, 1)
    parallel = pool(
        (1 + cosine) / 2,
        near * (1 + cosine) / 2,
        np.exp((cosine - 1) * 30),
        near * np.exp((cosine - 1) * 30),
        cosine**2,
    )
    out = dict(
        base=base,
        shared=add(v),
        wrong=add(axis(h[r[a], -1, rotated].astype(float))),
        previous=add(axis(h[r[a], -2, slot].astype(float))),
        parallel=np.c_[base, parallel],
    )
    assert all(np.isfinite(z).all() and z.shape[1] <= 10 for z in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from quietrace16 import labels

    h = development()[1]
    r, j = np.where(h[:, -1, :, 5] > 0)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = ~fire.any(1) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    r, j = r[quiet], j[quiet]
    z = features(h, r, j)
    scored = r < len(load_forecasts()[0])
    y = labels(r, j)[0]["deal"]
    for key in ("shared", "wrong"):
        v = z[key]
        for close in (True, False):
            g = scored & (v[:, 0] == 1) & (v[:, 1] >= np.exp(-1)) & ((v[:, 5] >= np.exp(-1)) == close)
            print(key, v.shape, close, g.sum(), y[g].sum(), y[g].mean())
