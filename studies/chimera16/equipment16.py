"""Compare individual inventory histories with within-team reassignment."""

import sys

import numpy as np
from adapter16 import run
from history16 import OUT
from social16 import peer_index


def channels(h, inventory):
    assert inventory.shape == (*h.shape[:3], 11)
    live = h[..., 5] > 0
    assert not inventory[~live].any()
    x = inventory.astype(np.float32)
    # Utility counts and depletion among players still active in both frames.
    utility = x[..., 1:6].sum(-1)
    changes = (utility[:, -6:-1] - utility[:, -5:]) * live[:, -5:]
    switch = (x[:, -5:, :, 0] - x[:, -6:-1, :, 0]) * live[:, -5:]
    z = np.concatenate(
        [x[:, -5:, :, :10], utility[:, -5:, ..., None] / 4, changes[..., None], switch[..., None], x[:, -5:, :, 10:11]],
        -1,
    )
    peer = peer_index(live[:, -1])
    rotated = np.take_along_axis(z, peer[:, None, :, None], axis=2)
    np.testing.assert_array_equal(z.reshape(-1, 2, 5, 14).sum(2), rotated.reshape(-1, 2, 5, 14).sum(2))
    no_carrier = z.copy()
    no_carrier[..., [0, 12]] = 0
    carrier = z.copy()
    carrier[..., [0, 12]] = rotated[..., [0, 12]]
    eligible = (live[:, -1, :5].sum(1) > 1) & z[:, -1, :, 0].any(1)
    assert not (carrier[eligible, -1, :, 0] * z[eligible, -1, :, 0]).any()
    return dict(carrier=carrier, person=z, peer=rotated, event=no_carrier, empty=np.zeros_like(z))


def builder(h):
    return channels(h, np.load(OUT / "inventory-local.npy", mmap_mode="r"))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "equipment")
