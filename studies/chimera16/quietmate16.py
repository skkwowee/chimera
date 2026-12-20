"""Living nonfocal teammates' discharge and slowdown in two half seconds.
Team totals are shared across variants. Near appends the same four counts
weighted by current 3D proximity. Wrong rotates intact action histories
cyclically among living nonfocal teammates at fixed locations. This is
replay-derived ally context, not evidence that a player perceived it.
"""

import numpy as np
from history16 import OUT
from peekstop16 import features as stopping


def features(h, r, j):
    r, j = np.asarray(r, dtype=int), np.asarray(j, dtype=int)
    assert r.shape == j.shape and r.ndim == 1 and (h[r, -1, j, 5] > 0).all()
    mates = 5 * (j[:, None] // 5) + (j[:, None] + np.arange(1, 5)) % 5
    a = r[:, None]
    living = h[a, -1, mates, 5] > 0
    gap = np.linalg.norm(h[a, -1, mates, :3] - h[r, -1, j, None, :3], axis=2)
    weight = np.exp(-gap / 500) * living
    # Compute only distinct teammate histories, using global development indices.
    unique, back = np.unique((10 * a + mates)[living], return_inverse=True)
    slots = unique % 10
    rows = unique // 10
    fire = np.load(OUT / "fireclock-local.npz")["counts"][rows, -2:, slots] > 0
    z = stopping(rows, slots)
    action = np.zeros((*living.shape, 4), np.float32)
    action[living] = np.c_[fire[:, 1], fire[:, 0], z["stop"][:, 2], z["lag"][:, 2]][back]
    ids = np.broadcast_to(np.arange(4), living.shape)
    peer = ids.copy()
    for step in (3, 2, 1):
        index = (ids + step) % 4
        peer = np.where(living & np.take_along_axis(living, index, axis=1), index, peer)
    np.testing.assert_array_equal(np.sort(peer, axis=1), ids)
    wrong = np.take_along_axis(action, peer[..., None], axis=1)
    team = action.sum(1)
    np.testing.assert_array_equal(team, wrong.sum(1))
    near = (weight[..., None] * action).sum(1)
    rotated = (weight[..., None] * wrong).sum(1)
    out = dict(team=team, near=np.c_[team, near], wrong=np.c_[team, rotated])
    assert all(np.isfinite(v).all() for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from quietrace16 import labels

    h = development()[1]
    r, j = np.where(h[:, -1, :, 5] > 0)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = ~fire.any(1) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    r, j = r[quiet], j[quiet]
    x = features(h, r, j)
    scored = r < len(load_forecasts()[0])
    assert scored.sum() == 92460
    y = labels(r, j)[0]["deal"]
    for key, v in x.items():
        print(key, v.shape)
        if key == "team":
            continue
        for col in (0, 2):
            for active in (False, True):
                g = scored & (v[:, col] == 1) & ((v[:, 4 + col] >= np.exp(-1)) == active)
                print(key, col, active, g.sum(), y[g].sum(), y[g].mean())
