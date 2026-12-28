"""Separate wall, speed and lateral opportunity at a kill. Development only."""

from functools import partial

import numpy as np
from worldkillaccess16 import main, pose, prepare, trigger


def controls(bank, context, possible, corner, speed, idx, u, i, j, peer, options, grid):
    base = bank["family"]

    def model(*x):
        return np.c_[base, *x]

    # Preserve the original eligibility mask while swapping the target of the strafe rays.
    wrong = idx[u, i, peer[u, j]]
    assert (wrong >= 0).all() and (peer[u, j] != j).all()
    placebo = options[wrong, 3:, :, 0].any(1).mean(1) * possible
    side = grid[:, 3:].any(1)
    bank.update(
        mask=model(possible),
        speed=model(possible, speed),
        lane=model(possible, corner),
        corner=model(possible, corner, speed),
        wrong=model(possible, placebo, speed),
        raw=model(corner),
        early=model(possible, side[:, 0], speed),
        late=model(possible, side[:, -1], speed),
    )
    tests = [("corner", k) for k in ("family", "mask", "speed", "lane", "wrong", "raw", "early", "late")] + [
        ("mask", "family"),
        ("speed", "mask"),
        ("lane", "mask"),
        ("raw", "family"),
    ]
    values = [("corner", "direct"), ("corner", "family"), ("mask", "direct"), ("lane", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            pose=partial(pose, history=True, extension=partial(prepare, extension=controls)),
            output="worldkillcorner16",
        ),
        edges=True,
    )
