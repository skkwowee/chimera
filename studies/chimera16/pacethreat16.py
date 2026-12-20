"""Player threat cues for the next pace change from data through the cutoff.

Sight samples use estimated field of view, map rays, smoke and flashes.
Path branches instead use static torso rays only, extrapolating the last
half-second displacement or its negative. These counterfactuals establish
neither perception nor which path will be taken. HP loss includes utility.
"""

import numpy as np
from firstrike16 import angles
from history16 import OUT


def context(d, h, r, j):
    """Return state and two augmented matrices in input row and slot order."""
    r, j = np.asarray(r), np.asarray(j)
    assert r.ndim == 1 and r.shape == j.shape and len(h) == len(d)
    assert ((r >= 0) & (r < len(d)) & (j >= 0) & (j < 10)).all()
    rows, idx = np.unique(r, return_inverse=True)
    x = h[rows, -1]
    live = x[:, :, 5] > 0
    assert live[idx, j].all()
    enemy = (1 - j[:, None] // 5) * 5 + np.arange(5)
    a = idx[:, None]
    b = j[:, None]
    valid = live[a, enemy]
    dist, aim = angles(x)
    near = np.exp(-dist[a, b, enemy] / 700) * valid
    view = np.load(OUT / "pastview-local.npz")["possible"][rows, -3:]
    shot = np.load(OUT / "fireclock-local.npz")["counts"][rows, -2:]
    hp = h[rows, -3:, :, 5]
    hurt = hp[:, :-1] > hp[:, 1:]
    common = [near.max(1), near.sum(1), x[idx, j, 5] / 100]
    for events in (shot, hurt):
        v = events.transpose(0, 2, 1)
        common.extend([v[idx, j], (near * v[a, enemy].any(2)).max(1)])
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    paths = [[], []]
    for incoming in (False, True):
        src, dst = (enemy, b) if incoming else (b, enemy)
        align = aim[a, src, dst] * valid
        now = view[:, -1][a, src, dst]
        recent = view[:, :-1].any(1)[a, src, dst]
        edge = src * 5 + dst % 5
        static = grid[r[:, None], edge, 0, 0, 0, 0]
        common.extend(
            [now.sum(1), recent.sum(1), align.max(1), (align * now).max(1), (align * near).max(1), static.sum(1)]
        )
        for direction in (0, 1):
            # Arrange the final axes as focal action, then opponent action.
            rays = grid[r[:, None], edge, direction, :2]
            if incoming:
                rays = rays.swapaxes(-1, -2)
            exposure = rays.mean(-1, dtype=np.float32)
            assert not exposure[~valid].any()
            mean = exposure.mean(-1)
            hold = exposure[..., 0]
            go = exposure[..., 1]
            paths[direction].extend(
                [
                    mean.max(1),
                    (mean * align[:, :, None]).max((1, 2)),
                    (go - hold).max((1, 2)),
                    (hold - go).max((1, 2)),
                    go.max((1, 2)),
                ]
            )
    state = np.column_stack(common)

    def pack(cols):
        return np.column_stack([state, *cols])

    result = dict(state=state, forward=pack(paths[0]), reverse=pack(paths[1]))
    assert all(v.shape[1] <= 35 and np.isfinite(v).all() for v in result.values())
    return result


if __name__ == "__main__":
    from history16 import development
    from plantcall16 import features

    d, h, _, _ = development()
    ix, _, _ = features(d, h)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    z = context(d, h, r, j)
    print({k: v.shape for k, v in z.items()})
    width = z["state"].shape[1]
    for k in ("forward", "reverse"):
        np.testing.assert_array_equal(z[k][:, :width], z["state"])
    print("direction changes", (z["forward"] != z["reverse"]).any(1).sum())
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[ix, -1, :, :, 0]
    enemy = np.arange(10)[None, :] // 5 != j[:, None] // 5
    np.testing.assert_array_equal(z["state"][:, 14], (rays[i, j] & enemy).sum(1))
    np.testing.assert_array_equal(z["state"][:, 20], (rays[i, :, j] & enemy).sum(1))
