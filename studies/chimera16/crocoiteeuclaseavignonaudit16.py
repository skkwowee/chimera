"""Compare matched ablations and check reproducibility of the outer-fold network."""

import numpy as np
from crocoiteeuclaseavignonjudge16 import cache, judge, read

if __name__ == "__main__":
    nested = read("nested", cache)
    models = read("strip", cache)
    for k in ["strict_", "teams_", "maps_"]:
        np.testing.assert_allclose(models[k + "full"][:, :8], nested[k + "outer"])
    judge(
        "strip",
        "audit",
        [("mixfull", "mix" + tag) for tag in ["gun", "step", "flat", "blind", "wrong", "lag", "other", "current"]],
    )
