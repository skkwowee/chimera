"""Test who moves and slows under pressure, conditional on team movement summaries."""

import numpy as np
from firstrike16 import angles
from history16 import OUT
from orderparts16 import main
from social16 import peer_index


def recipes(h, state, full):
    live = h[:, -1, :, 5] > 0
    n = len(h)
    active = live.reshape(n, 2, 5)
    count = active.sum(2).clip(min=1)

    def average(x):
        return (x * live).reshape(n, 2, 5).sum(2) / count

    def center(x):
        return (x - average(x).repeat(5, axis=1)) * live

    speed = np.linalg.norm(np.diff(h[:, -3:, :, :2], axis=1), axis=-1).clip(max=150) / 120
    now = speed[:, 1]
    slowing = (speed[:, 0] - now).clip(min=0)
    dist, aim = angles(h[:, -1])
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    danger = (aim * valid * np.exp(-dist / 1200)).max(1)
    exposed = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1].any(1)
    hp = h[:, -1, :, 5] / 100
    gear = h[:, -1, :, 7] / 5000
    fields = (danger, exposed, hp, gear)
    base = np.column_stack(
        [
            full,
            average(now),
            average(slowing),
            average(center(now) ** 2),
            average(now < 0.1),
            average(danger),
            average(exposed),
        ]
    )
    idx = peer_index(live)
    motions = np.stack([center(now), center(slowing)], -1)
    moved = np.take_along_axis(motions, idx[..., None], axis=1)
    np.testing.assert_array_equal(np.sort(motions.reshape(n, 2, 5, 2), 2), np.sort(moved.reshape(n, 2, 5, 2), 2))

    def bind(m):
        return np.column_stack([base, *[average(m[..., i] * center(f)) for f in fields for i in range(2)]])

    return dict(team=base, person=bind(motions), peer=bind(moved))


if __name__ == "__main__":
    main(recipes, "pace")
