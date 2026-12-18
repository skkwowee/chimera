"""Separate fine current alignment from the preceding half-second response to a sightline."""

import sys

import numpy as np
from competition16 import degrees
from firstrike16 import I, J
from history16 import OUT
from projecthit16 import main, recipes


def build(h):
    assert "--utility" in sys.argv
    valid, models = recipes(h)
    base = models["forward"]
    del models
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    now = seen[:, -1, I, J]
    prev = seen[:, -2, I, J]
    onset = prev & ~seen[:, -4:-2][:, :, I, J].any(1)
    frozen = h[:, -2].copy()
    old = degrees(frozen)[:, I, J]
    frozen[:, :, 3:5] = h[:, -1, :, 3:5]
    end = degrees(frozen)[:, I, J]
    current = degrees(h[:, -1])[:, I, J]
    close = np.exp(-current / 5)
    exact = np.exp(-current / 1.5)
    reverse = J * 5 + I % 5
    assert np.array_equal(I[reverse], J) and np.array_equal(J[reverse], I)

    def both(z):
        return np.dstack([z, z[:, reverse]]).astype("f")

    precise = both(np.dstack([close, exact, close * now, exact * now, prev * close, onset, onset * close]))
    fixed = np.dstack([base, precise])
    del base
    gain = ((old - end) / 20).clip(-1, 1)
    acquire = prev * (old >= 10) * (old - end >= 10)
    settle = prev * np.exp(-end / 5)
    response = np.dstack(
        [gain * prev, gain * onset, acquire, settle, settle * onset, settle * now, acquire * now, acquire * onset]
    ).astype("f")

    def shuffle(same):
        perm = np.broadcast_to(np.arange(50), valid.shape).copy()
        for flag in [True, False] if same else [None]:
            mask = valid if flag is None else valid & (now == flag)
            # For each observer rotate among opposing live slots.
            for offset in range(4, 0, -1):
                alt = I * 5 + (J + offset) % 5
                perm = np.where(mask & mask[:, alt], alt, perm)
        np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(50), valid.shape))
        if same:
            np.testing.assert_array_equal(np.take_along_axis(now, perm, 1), now)
        print("moved", same, ((perm != np.arange(50)) & acquire & valid).sum(), (acquire & valid).sum())
        return np.take_along_axis(response, perm[..., None], axis=1)

    return valid, dict(
        precise=fixed,
        turn=np.dstack([fixed, both(response)]),
        swap=np.dstack([fixed, both(shuffle(False))]),
        matched=np.dstack([fixed, both(shuffle(True))]),
    )


if __name__ == "__main__":
    main(build, "lockhit")
