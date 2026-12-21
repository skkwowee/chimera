"""Inputs for a second distinct damage exchange, development only.

Use Maple's four endpoints. Replace Maple's economic proxy for readiness
with the held item, remaining bullets, reload and blind flags throughout.
Add Birch projected wall, smoke and timing tests. Each endpoint is a
spectator estimate. No future gun or sight event enters these predictors.
For labels take the first unique directed pair and the next unique
different pair by tick 192. Ignore repeated damage on the first edge.
Ambiguous steps terminate the sequence. Compare each second pair to
the first, including one reversal and six other possible relationships.
"""

import numpy as np
from birchgrid16 import CACHE
from history16 import OUT
from islegrid16 import FILE as ISLE
from islegrid16 import I, J
from maplegrid16 import FILE
from shoalgrid16 import REV

GRID = OUT / "sprucegrid-local.npz"


def relations():
    a, b = I[:, None], J[:, None]
    return np.select(
        [(a == I) & (b == J), (a == J) & (b == I), b == J, a == I, a == J, b == I, a // 5 == I // 5],
        [-1, 0, 1, 2, 3, 4, 5],
        6,
    )


def outcome(r, valid):
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, :, 0][:, I, J]
    assert ((t > 0) <= valid).all() and t.max() <= 192
    t = np.where(t > 0, t, 999)
    a, b, c = np.sort(t, axis=1)[:, :3].T
    u, v = np.argsort(t, axis=1)[:, :2].T
    first = np.where(a < b, u + 50 * (a >= 64), 100)
    second = np.where((a < b) & (b < c), v, 50)
    rel = np.where(second < 50, relations()[u, v], 7)
    assert rel.min() >= 0
    with np.load(ISLE) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(np.where(first < 100, first % 50, 50), f["pos"][:, 1])
        np.testing.assert_array_equal(np.where(first < 100, a, 999), f["delay"][:, 1])
    print("Distinct directed hits", len(r), (first < 100).sum(), np.bincount(rel))
    return first, second, rel, np.where(second < 50, b, 999)


def main():
    with np.load(FILE) as f:
        z = dict(f)
    r, x, valid = z["r"], z["grid"], z["valid"]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -4:]
    ready = (gear[..., 0] >= 4) & (gear[..., 1] > 0) & (gear[..., 2] == 0)
    loaded = ready[:, :, I].transpose(0, 2, 1) & (x[..., 14] == 0) & valid[..., None]
    x[..., 5] = loaded
    x[..., 6] = loaded[:, REV]
    w = x[..., 1] * x[..., 8] * loaded
    v = w.reshape(-1, 2, 5, 5, 4)
    friends = (v.sum(2, keepdims=True) - v).reshape(w.shape)
    x[..., 24] = friends * valid[..., None]
    x[..., 29] = w
    x[..., 30] = w * friends
    x[..., 31] = w[:, REV] * friends
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(valid, f["valid"])
        opening = f["probe"][:, :, 0]
        clear = opening[..., 1].astype("f")
        aim = opening[..., 2].astype("f") / 255
        chance = clear * f["ready"][:, I] * (0.15 + 0.85 * aim)
        block = np.concatenate([clear, clear * aim, chance, chance[:, REV]], 2).astype("e")
    first, second, rel, delay = outcome(r, valid)
    assert not x[~valid].any() and not block[~valid].any()
    np.savez(GRID, **z, block=block, first=first, second=second, rel=rel, delay=delay)


if __name__ == "__main__":
    main()
