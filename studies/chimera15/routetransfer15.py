"""Evaluate route sensitivity after excluding both the evaluated map and teams."""

import numpy as np
from mapscene15 import inputs
from routeconfirm15 import perturb
from scene15 import SEEDS
from substitute15 import run
from swing15 import DEST

MODES = ("routes", "team", "opponent", "nearest", "mean", "recent", "older")
if __name__ == "__main__":
    run("routetransfer", (*SEEDS, 2215, 2315, 2415), MODES, perturb, True, inputs)
    np.testing.assert_allclose(
        np.load(DEST / "routetransfer-partial.npy"), np.load(DEST / "mapfine-partial.npy"), atol=1e-6, rtol=0
    )
    print("Map-excluded reference reproduced")
