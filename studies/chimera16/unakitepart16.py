"""Unakite follow-up. Which measurements explain the lane update?

Refit Geometry across development splits. Replace earlier geometry on
the two samples ending at the equalizer but keep the earlier projected
lanes, route probes, body and events. Test partial channel replacements
in strict. Range is exponential distance. Open adds wall, smoke, field
of view subject to flash and smoke, and visible distance. Aim updates
only two angular alignment channels, including angles behind walls.
Visibility interactions are derived again for consistency. These are
diagnostics of feature groups, not a reconstruction of perception.
"""

import numpy as np
from rubynet16 import Race, run
from unakitenet16 import BANK, OUT, build, previous

MAIN = ("geometry",)
TEST = ("range", "open", "aim")


def path(s, key):
    return OUT / f"unakitepart-{s}-{key}-local.npz"


def inputs(z, key):
    if "earlier" not in z:
        z["earlier"] = previous(z)
        with np.load(BANK) as f:
            np.testing.assert_array_equal(z["kills"], f["kills"])
            z["rays"] = f["edges"]
    old = z["earlier"]
    state = z.copy()
    for k in ("routes", "rays", "packets", "packet", "damage", "x", "past", "weapon", "helmet"):
        state[k] = z[k][old]
    if key != "geometry":
        g = z["geom"][old]
        cols = {"range": [0], "open": [0, 1, 2, 3], "aim": [4, 5]}[key]
        g[..., cols] = z["geom"][..., cols]
        changed = old != np.arange(len(old))
        for j, src in [(6, 4), (7, 0)]:
            g[changed, ..., j] = g[changed, ..., 3] * g[changed, ..., src]
        state["geom"] = g
    return build(state, "motion")


if __name__ == "__main__":
    run(MAIN, TEST, path, Race, build=inputs)
