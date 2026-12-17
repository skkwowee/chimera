"""Separate ongoing contact timing from player stopping and heading changes."""

import numpy as np
from draw16 import builder
from firstrike16 import I, J, main
from history16 import DEST
from social16 import peer_index


def features(h):
    valid, recipes = builder(h)
    x = np.delete(recipes["state"], slice(16, 20), axis=2)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:] > 0
    np.testing.assert_array_equal(x[..., 16], hit.any(1)[:, I, J])

    def timing(events):
        z = []
        for a, b in ((I, J), (J, I)):
            pair = events[:, :, a, b]
            last = pair[:, -1]
            z.extend([last, pair[:, -2], pair.sum(1) > 1, last * x[..., 10], last * x[..., 11]])
        return np.stack(z, -1)

    recent = timing(hit)
    v = np.diff(h[:, -3:, :, :3], axis=1) / 120
    old, now = np.linalg.norm(v, axis=3).clip(0, 1.2).transpose(1, 0, 2)
    reversal = (-(v[:, 0] * v[:, 1]).sum(2)).clip(0, 1)
    stop = (old - now).clip(min=0)
    motion = np.stack([old, stop, reversal, np.exp(-8 * now)], -1)
    idx = peer_index(h[:, -1, :, 5] > 0)
    swapped = np.take_along_axis(motion, idx[..., None], axis=1)

    def movement(m):
        return np.dstack([m[:, I], m[:, J], m[:, I, 1] * x[..., 10], m[:, J, 1] * x[..., 11]])

    move = movement(motion)
    return valid, dict(
        clock=np.dstack([x, recent]),
        motion=np.dstack([x, move]),
        both=np.dstack([x, recent, move]),
        reverse=np.dstack([x, timing(hit[:, ::-1]), move]),
        peer=np.dstack([x, recent, movement(swapped)]),
    )


if __name__ == "__main__":
    main(features, "renew")
