"""Compare pre-shot stopping, motion and cue interactions."""

import numpy as np
from crocoiteeuclasefirecontext16 import experiment
from crocoiteeuclasefiremotion16 import FILE as MOTION
from crocoiteeuclasefirenet16 import ROOT, transform

FILE = ROOT / "crocoiteeuclaseonsetpace-local.npz"
MODES = ("move", "fire", "all")


def design(a, b, mode):
    x = transform(a, "noshot")
    for key, off in (("own", 0), ("rival", 41)):
        v = b[key]
        cols = v[:, :, [0, 1, 2, 3, 4]]
        if mode == "fire":
            cols *= v[:, :, 7, None]
        if mode == "all":
            cols *= v[:, :, [4, 7, 8, 9]].max(2, keepdims=True)
        x[:, :, off + np.array([8, 9, 10, 13, 16])] = 3 * cols
    x[~a["live"]] = 0
    return x


if __name__ == "__main__":
    experiment(MOTION, MODES, design, FILE)
