"""Static torso-ray alternatives for live players at forecast time.

The path grid contains .5, 1 and 1.5 seconds only. At each horizon and
direction of sight, score holding, continuing, and the mean of the two
turns against four equally weighted enemy options. Each score retains
the largest exposure across individual enemies. The fourth score weights
continuation exposure by the observer's current alignment to that enemy
(or to the focal player for incoming rays) before taking the maximum.

Reversal negates extrapolated movement for both players, retaining cutoff
alignment. These are geometry probes, with no predicted visibility through
smokes, accounting for blindness, or assumption of player awareness.
"""

import numpy as np
from firstrike16 import angles
from history16 import OUT


def features(d, h, r, j):
    """Return extra columns only, ordered by horizon then outgoing/incoming."""
    r, j = np.asarray(r), np.asarray(j)
    assert r.ndim == 1 and r.shape == j.shape and len(h) == len(d)
    assert ((r >= 0) & (r < len(d)) & (j >= 0) & (j < 10)).all()
    rows, idx = np.unique(r, return_inverse=True)
    x = h[rows, -1]
    live = x[:, :, 5] > 0
    assert live[idx, j].all()
    _, aim = angles(x)
    focal = j[:, None]
    enemy = (1 - focal // 5) * 5 + np.arange(5)
    valid = live[idx[:, None], enemy]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    assert grid.shape == (len(d), 50, 2, 3, 4, 4)
    parts = [[], []]
    for incoming in (False, True):
        src, dst = (enemy, focal) if incoming else (focal, enemy)
        edge = 5 * src + dst % 5
        align = aim[idx[:, None], src, dst] * valid
        for sign in (0, 1):
            rays = grid[r[:, None], edge, sign]
            if incoming:
                rays = rays.swapaxes(-1, -2)
            # Average over the other player's alternatives, leaving focal action.
            exposure = rays.mean(-1, dtype=np.float32)
            assert not exposure[~valid].any()
            hold, go, left, right = exposure.transpose(3, 0, 1, 2)
            scores = [hold, go, (left + right) * 0.5, go * align[:, :, None]]
            parts[sign].append(np.stack([z.max(1) for z in scores], axis=2))
            del exposure, hold, go, left, right, scores, rays
    forward, reverse = [np.concatenate(v, axis=2).reshape(len(r), 24) for v in parts]
    assert np.isfinite(forward).all() and np.isfinite(reverse).all()
    return dict(short=forward[:, :8].copy(), long=forward, reverse=reverse)


if __name__ == "__main__":
    from history16 import development
    from plantcall16 import features as windows

    d, h, _, _ = development()
    ix, _, _ = windows(d, h)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    z = features(d, h, r, j)
    print({key: a.shape for key, a in z.items()})
    np.testing.assert_array_equal(z["short"], z["long"][:, :8])
    for name in ("long", "reverse"):
        data = z[name].reshape(-1, 3, 2, 4)
        assert ((data >= 0) & (data <= 1)).all()
        assert (data[..., 3] <= data[..., 1]).all()
    # Independent indexing of opponent-to-player rays for a continuing focal player.
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    for slot in range(10):
        mask = j == slot
        edges = np.arange(5) * 5 + (1 - slot // 5) * 25 + slot % 5
        expected = grid[r[mask, None], edges, 0, :, :, 1].mean(-1).max(1)
        np.testing.assert_array_equal(expected, z["long"][mask, 5::8])
    print("changed by reversal", (z["long"] != z["reverse"]).any(1).sum())
    print("differs at later horizons", (z["long"][:, 8:] != np.tile(z["short"], (1, 2))).any(1).sum())
