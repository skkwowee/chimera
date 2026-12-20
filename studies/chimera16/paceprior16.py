"""Refit the pace study using prior ticks, preserving the original downstream caches."""

import numpy as np
import pandas as pd
from history16 import OUT
from paceall16 import main

if __name__ == "__main__":
    main("poseprior", "paceprior")
    a, b = [pd.read_csv(OUT / f"{name}.csv") for name in ("paceall", "paceprior")]
    np.testing.assert_array_equal(a.iloc[:, :8], b.iloc[:, :8])
    for split in ("teams", "maps"):
        with np.load(OUT / f"paceall-{split}-local.npz") as old, np.load(OUT / f"paceprior-{split}-local.npz") as new:
            for k in ("r", "j", "base", "own", "both"):
                np.testing.assert_allclose(old[k], new[k], atol=1e-8)
