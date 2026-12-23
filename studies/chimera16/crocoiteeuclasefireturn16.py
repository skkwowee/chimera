"""Compare post-cue movement, angular alignment and sight transitions.
Training and inference inputs end at the original decision."""

import numpy as np
from crocoiteeuclasefirecontext16 import experiment
from crocoiteeuclasefiremotion16 import FILE as MOTION
from crocoiteeuclasefirenet16 import ROOT, transform

FILE = ROOT / "crocoiteeuclasefireturn-local.npz"
MODES = ("turn", "brake", "vision", "seen", "fire", "foot", "hurt", "any", "wrong", "silent")


def design(a, b, mode):
    x = transform(a, "noshot")
    for key, off in (("own", 0), ("rival", 41)):
        v = b[key]
        turn = v[:, :, :2]
        if mode == "turn":
            cols = turn
        elif mode == "brake":
            cols = v[:, :, 2:4]
        elif mode == "vision":
            cols = v[:, :, 5:7]
        else:
            simple = dict(seen=4, fire=7, foot=8, hurt=9)
            trigger = v[:, :, simple[mode]] if mode in simple else v[:, :, [4, 7, 8, 9]].max(2)
            if mode == "wrong":
                trigger = np.take_along_axis(trigger, a["order"], axis=1)
            if mode == "silent":
                trigger = 1 - trigger
            cols = turn * trigger[:, :, None]
        x[:, :, off + 8 : off + 10] = cols * 3
    x[~a["live"]] = 0
    return x


if __name__ == "__main__":
    experiment(MOTION, MODES, design, FILE)
