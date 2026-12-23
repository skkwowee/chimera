"""Distinguish fresh firearm onsets, continuing fire and camera response."""

import numpy as np
from crocoiteeuclasefirecontext16 import experiment
from crocoiteeuclasefirenet16 import ROOT, transform
from crocoiteeuclaseonsetinput16 import FILE as INPUT

FILE = ROOT / "crocoiteeuclaseonsetnet-local.npz"
MODES = ("start", "repeat", "recent", "split", "turn", "hidden", "near", "late", "wrong")


def design(a, b, mode):
    x = transform(a, "noshot")
    for key, off in (("own", 0), ("rival", 41)):
        v = b[key]
        if mode == "start":
            cols = v[:, :, [0, 2]]
        elif mode == "repeat":
            cols = v[:, :, [1, 3]] * v[:, :, 1, None]
        elif mode == "recent":
            cols = v[:, :, [3, 4]]
        elif mode == "split":
            cols = v[:, :, [0, 1]]
        else:
            active = v[:, :, 5].copy()
            if mode in ("hidden", "near"):
                active *= 1 - v[:, :, 8]
            if mode == "near":
                active *= v[:, :, 11]
            if mode == "late":
                active *= v[:, :, 7]
            cols = v[:, :, 9:11] * active[:, :, None]
            if mode == "wrong":
                cols = np.take_along_axis(cols, a["order"][:, :, None], axis=1)
        x[:, :, off + 8 : off + 10] = 3 * cols
    x[~a["live"]] = 0
    return x


if __name__ == "__main__":
    experiment(INPUT, MODES, design, FILE)
