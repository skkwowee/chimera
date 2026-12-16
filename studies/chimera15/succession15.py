"""Learn joint movement by predicting whether a teammate will take over a location."""

import sys

import numpy as np
from inherit15 import labels
from nextmark15 import run

MODES = ("takeover", "takeoverpeer", "arrival", "arrivalpeer")


def targets(h, idx):
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    np.testing.assert_array_equal(h[i, -1], h[j, 6])
    future = labels(h[i, -1], h[j, -1])[..., [0, 2]]
    active = h[i, -1, :, 5] > 0
    out = np.full((len(h), 10, 2), -1, dtype=np.int64)
    out[i] = np.where(active[:, :, None], future, -1)
    assert (out[:, :, 1] <= out[:, :, 0]).all()
    return out


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    run("successionmaps" if transfer else "succession", MODES, targets, transfer)
