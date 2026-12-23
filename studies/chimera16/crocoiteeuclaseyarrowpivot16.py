"""Distinguish historical step proximity from later turn alignment and reverse turns."""

import numpy as np
from crocoiteeuclaseyarrownet16 import features, run, store


def blocks(data):
    with np.load(store("data")) as f:
        core = np.dstack([features(data, 32, "cue"), f["geometry"][:, :, [0, 1, 2, 3, 4, 5, 8, 10, 12, 14, 16]]])
        step = f["earlystep"]
        yield "range", np.dstack([core, step[:, :, :2]])
        yield "gain", np.dstack([core, step[:, :, [2, 3, 6, 7]]])
        yield "reverse", np.dstack([core, step[:, :, :2], step[:, :, 4:6]])
        yield "placebo", np.dstack([core, step[:, :, :2], f["wrongstep"][:, :, [2, 3, 6, 7]]])


if __name__ == "__main__":
    run(blocks, "pivot")
