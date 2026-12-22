"""Beryl. Update the ray projections for the +64 encounter forecast.

Re-use Almandine timing, heading and loss unchanged. Primary strict
summed Brier on all 70 outcomes of the player's first gun damage
exchange within two seconds plus null, averaged over living players
then pauses. Compare refreshed forward with current only. Back reverses
motion for both endpoints and also lags Iris partner context.
See berylwindow16 for a pure reversal test.
Other permutes projected edges by living
rival, keeping the current slice fixed. Scramble reverses the four
forward time bins. Bare drops projected aim and readiness. Short
repeats the first forward step. Remaining controls follow Almandine.
Development only. Both sides visible to this spectator model.
"""

import numpy as np
from almandinenet16 import OUT, K, Pivot, V, inputs, run
from berylbank16 import BANK
from gapfresh16 import rotate

MAIN = ("pivot", "static", "back", "direct")
TEST = ("other", "scramble", "bare", "short", "quiet", "peer", "still", "teamcue")


def path(s, key):
    return OUT / f"berylnet-{s}-{key}-local.npz"


def rays(z):
    if "fresh" not in z:
        with np.load(BANK) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            z["fresh"] = f["edges"]
    return z["fresh"]


def build(z, key):
    data = rays(z)
    idx = dict(back=[0, 5, 6, 7, 8], scramble=[0, 4, 3, 2, 1], short=[0, 1, 1, 1, 1]).get(key, [0, 1, 2, 3, 4])
    q = data[:, :, idx]
    if key == "other":
        side = rotate(z["live"])
        edge = np.where(z["live"][:, K], V * 5 + side[:, K] % 5, np.arange(50))
        q[:, :, 1:] = np.take_along_axis(q[:, :, 1:], edge[:, :, None, None], axis=1)
    if key == "bare":
        q[:, :, 1:, 1:] = 0
    return inputs(dict(z, rays=q), key)


if __name__ == "__main__":
    run(MAIN, TEST, path, Pivot, build)
