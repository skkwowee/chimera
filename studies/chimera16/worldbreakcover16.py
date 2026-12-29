"""Projected loss of static sight during a return duel. Development only."""

from functools import partial

import numpy as np
from gapcorner16 import paths
from worldduelmotion16 import main, motion, start


def experiment(x, prev, gap, lag, live, peer, ready, s, b, assign, designs, mats, *, frame):
    controls, base, *_ = motion(x, prev, gap, lag, live, peer, ready, s, b, assign, designs, mats)
    use = (gap <= 8) & (lag <= 8)
    # paths converts a nominal 16-tick displacement into capped 8-tick strides.
    past = x.copy()
    past[:, :, :2] -= (x[:, :, :2] - prev[:, :, :2]) * (16 * use / gap)[:, None, None]
    e, a, t, grid = paths(frame, x, past)
    n = len(x)
    idx = np.full((n, 10, 10), -1)
    idx[e, a, t] = np.arange(len(e))
    row = np.arange(n)
    pair = np.c_[idx[row, s, b], idx[row, b, s]]
    assert (pair >= 0).all()
    exposed = ready[e, a, t][pair]
    closed = (~grid[pair]) & exposed[:, :, None, None, None]
    assert not closed[~use, :, :3].any()
    # Discount closed rays seen farther out at 250, 500 and 1000 ms.
    timing = (closed * np.array([1.0, 0.5, 0.25])[None, None, None, :, None]).max(3)
    lateral = timing[:, :, 3:, 1].max(2)
    own = timing[:, :, 0, 1]
    reverse = timing[:, :, 1, 1]
    swap = timing[:, :, 2, 1]
    both = timing[:, :, 0, 2]
    print(
        "exposed, lateral option, predicted break, reversed, both move",
        exposed.any(1).sum(),
        lateral.any(1).sum(),
        own.any(1).sum(),
        reverse.any(1).sum(),
        both.any(1).sum(),
        flush=True,
    )
    frozen = np.c_[base["speed"], assign(exposed)]
    corner = np.c_[frozen, assign(lateral)]
    models = dict(
        mask=base["mask"],
        speed=base["speed"],
        frozen=frozen,
        corner=corner,
        breakaway=np.c_[corner, assign(own)],
        reverse=np.c_[corner, assign(reverse)],
        swap=np.c_[corner, assign(swap)],
        both=np.c_[corner, assign(both)],
    )
    refs = dict(
        mask="mask",
        speed="mask",
        frozen="speed",
        corner="frozen",
        breakaway="corner",
        reverse="breakaway",
        swap="breakaway",
        both="breakaway",
    )
    controls = dict(
        motion=controls["motion"],
        matched=np.c_[controls["motion"], 0.25 * exposed, 0.25 * lateral, 0.25 * own, 0.25 * both],
    )
    comparisons = [
        ("speed", "mask"),
        ("corner", "frozen"),
        ("breakaway", "corner"),
        ("reverse", "breakaway"),
        ("swap", "breakaway"),
        ("both", "breakaway"),
        ("breakaway", "direct"),
    ]
    return controls, models, refs, comparisons, "worldbreakcover16"


if __name__ == "__main__":
    main(extension=partial(start, experiment=experiment), with_state=True, with_history=True)
