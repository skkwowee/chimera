"""Almandine. Refit on stale states or synthetic view histories.

Hold the +64 risk set, targets and clock fixed for every refit. Prior
keeps observations at +32. Health adds +64 HP and armor. Held updates
observations with +32 headings, Other uses a teammate's heading change
where available. Both reproject bearings and lines of sight.
"""

import numpy as np
from almandinehold16 import BANK
from almandinenet16 import OUT, Pivot, inputs, run
from yarrowbank16 import BANK as EARLIER

MAIN = ("prior", "held")
TEST = ("other", "health")


def path(s, key):
    return OUT / f"almandinefreeze-{s}-{key}-local.npz"


def build(z, key):
    q = dict(z)
    if key in ("held", "other"):
        with np.load(BANK) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            for k in ("past", "geom", "packet", "x"):
                q[k] = f[f"{key}_{k}"]
    else:
        assert key in ("prior", "health")
        with np.load(EARLIER) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            assert not (z["active"] & ~f["active"]).any()
            for k in ["geom", "packet", "past", "x", "packets", "history", "hits", "damage", "plant"]:
                q[k] = f[k]
        if key == "health":
            for k in ("past", "x"):
                q[k][:, -1, :, 5:7] = z[k][:, -1, :, 5:7]
    return inputs(q, "pivot")


if __name__ == "__main__":
    run(MAIN, TEST, path, Pivot, build)
