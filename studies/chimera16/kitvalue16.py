"""Separate kit possession from player assignment while keeping other equipment aligned."""

import sys

import numpy as np
from adapter16 import run
from equipment16 import builder as equipment
from history16 import OUT
from social16 import peer_index


def builder(h):
    z = equipment(h)["person"]
    assert not z[..., 13].any()
    kits = np.load(OUT / "kits-local.npy", mmap_mode="r")[:, -5:]
    live = h[:, -5:, :, 5] > 0
    assert not kits[~live].any() and not kits[:, :, :5].any()
    actual = z.copy()
    actual[..., 13] = kits
    peer = z.copy()
    peer[..., 13] = np.take_along_axis(kits, peer_index(live[:, -1])[:, None, :], axis=2)
    np.testing.assert_array_equal(peer[..., 13].sum(-1), kits.sum(-1))
    return dict(person=actual, peer=peer, event=z, empty=np.zeros_like(z))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "kitvalue")
