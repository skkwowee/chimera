"""Freeze the current engagement model and vary prior cue source or heading change features in refits."""

import numpy as np
from crocoiteeuclaseyarrownet16 import features, run, store


def blocks(data):
    core = features(data, 32, "cue")
    with np.load(store("data")) as f:
        # Angle gain and loss, previous ray, flash-gated cone, smoke, closing speed and reopening.
        geo = f["geometry"][:, :, [0, 1, 2, 3, 4, 5, 8, 10, 12, 14, 16]]
        motion = np.dstack([core, geo])
        yield "motion", motion
        yield "vision", np.dstack([motion, f["vision"]])
        for name in ("earlystep", "latestep", "wrongstep", "earlyshot", "wrongshot"):
            yield name, np.dstack([motion, f[name][:, :, [0, 1, 2, 3, 6, 7]]])


if __name__ == "__main__":
    run(blocks, "turn")
