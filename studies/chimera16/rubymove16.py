"""Ruby. Do bilateral projected lanes improve the race to break a tie?
Compare simultaneous motion with frozen lanes, reversed movement and
future lane estimates assigned to a different live opposing player.
Only measurements available at the current gun kill enter the model.
"""

import numpy as np
import torch
from dahliabank16 import REV, K, V
from gapfresh16 import rotate
from rubybank16 import BANK
from rubynet16 import OUT, Race, make, run, tensor

MAIN = ("motion", "static")
TEST = ("reverse", "misplaced")


def path(s, key):
    return OUT / f"rubymove-{s}-{key}-local.npz"


def inputs(z, key):
    a, e, *tail = make(z, "race")
    if "rays" not in z:
        with np.load(BANK) as f:
            np.testing.assert_array_equal(z["kills"], f["kills"])
            z["rays"] = f["edges"]
    bins = {"static": [0] * 5, "reverse": [0, 5, 6, 7, 8]}.get(key, [0, 1, 2, 3, 4])
    rays = z["rays"][:, :, bins].copy()
    x = np.concatenate([rays, rays[:, REV]], axis=-1)
    if key == "misplaced":
        sub = rotate(z["live"])
        x[:, :, 1:] = x[np.arange(len(x))[:, None], 5 * V + sub[:, K] % 5, 1:]
    return a, torch.cat([e, tensor(x.reshape(len(x), 50, -1))], -1), *tail


if __name__ == "__main__":
    run(MAIN, TEST, path, Race, build=inputs)
