"""Bounded relative motion and projected aim after first damage. Development only."""

from functools import partial

import numpy as np
from worlddueltrack16 import degrees, main, start


def motion(x, prev, gap, lag, live, peer, ready, s, b, assign, designs, mats, *, frame=None):
    row = np.arange(len(x))
    use = (gap <= 8) & (lag <= 8)
    velocity = (x[:, :, :2] - prev[:, :, :2]) / gap[:, None, None]
    speed = np.linalg.norm(velocity, axis=2)
    velocity *= np.minimum(1, (250 / 64) / speed.clip(min=0.001))[:, :, None] * use[:, None, None]
    swapped = velocity[row[:, None], peer]
    np.testing.assert_allclose(
        velocity.reshape(len(x), 2, 5, 2).sum(2), swapped.reshape(len(x), 2, 5, 2).sum(2), atol=1e-8
    )
    print(
        "coverage / exact / both exchangeable / capped live observations",
        use.sum(),
        (use & (lag == 0)).sum(),
        (use & (peer[row, s] != s) & (peer[row, b] != b)).sum(),
        (use[:, None] & live & (speed > 250 / 64)).sum(),
        flush=True,
    )
    diff = x[row, b, :2] - x[row, s, :2]
    line = diff / np.linalg.norm(diff, axis=1, keepdims=True).clip(min=1)
    lateral = line[:, ::-1] * np.array([-1, 1])

    def movements(vel):
        shooter, target = vel[row, s], vel[row, b]
        return (
            np.c_[
                np.linalg.norm(shooter, axis=1),
                np.linalg.norm(target, axis=1),
                abs(((target - shooter) * lateral).sum(1)),
                abs((target * lateral).sum(1)),
            ]
            * 64
            / 250
        )

    def project(vel, ticks):
        moved = x.copy()
        moved[:, :, :2] += vel * ticks[:, None, None]
        delta = (np.exp(-degrees(moved) / 16) - np.exp(-degrees(x) / 16)) * ready
        return np.c_[delta[row, s, b], delta[row, b, s]]

    shift = project(velocity, np.minimum(lag, 8))
    assert not shift[lag == 0].any()
    ahead = project(velocity, np.full(len(x), 8))
    reverse = project(-velocity, np.full(len(x), 8))
    speed = movements(velocity)
    base = np.c_[mats["current"], assign(use)]
    moving = np.c_[base, assign(speed)]
    models = dict(
        timing=mats["timing"],
        current=mats["current"],
        mask=base,
        speed=moving,
        swap=np.c_[base, assign(movements(swapped))],
        refresh=np.c_[moving, assign(shift)],
        forward=np.c_[moving, assign(ahead)],
        backward=np.c_[moving, assign(reverse)],
    )
    refs = dict(
        timing="timing",
        current="timing",
        mask="current",
        speed="mask",
        swap="speed",
        refresh="speed",
        forward="speed",
        backward="forward",
    )
    controls = dict(
        expanded=designs["expanded"], motion=np.c_[designs["expanded"], 0.25 * use, 0.25 * speed, 0.25 * ahead]
    )
    comparisons = [
        ("current", "timing"),
        ("speed", "mask"),
        ("swap", "speed"),
        ("refresh", "speed"),
        ("forward", "speed"),
        ("backward", "forward"),
        ("forward", "direct"),
    ]
    return controls, models, refs, comparisons, "worldduelmotion16"


if __name__ == "__main__":
    main(extension=partial(start, experiment=motion), with_state=True, with_history=True)
