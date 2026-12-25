"""Separate immediate contact evidence from later replies. Development only."""

import numpy as np
from worldreplysight16 import main as run


def mix(estimates, assess, total, row, cache, designs, rates, weights, early, late, left):
    f0, l0 = estimates["update"]
    f1, l1 = estimates["full"]

    def keep(name, fast, late_forecast):
        # Preserve baseline delayed edge masses. Allocate the rest between early edges and no reply.
        conditional = fast / (1 - total(late_forecast)[row]).clip(1e-12)
        assess(name, conditional * (1 - total(l0)[row]), l0)

    for name in ["full", "peer", "flash", "hit"]:
        keep("keep_" + name, *estimates[name])
    # Preserve the immediate channel instead, conditioning the delayed forecast on no early reply.
    assess("first", f1, l0 * (1 - total(f1)[row]) / (1 - total(f0)[row]).clip(1e-12))
    # Hold the probability of each timing bin fixed and only redistribute shooter-target identities.
    assess("identity", f1 * total(f0)[row] / total(f1)[row].clip(1e-12), l0)
    # Reverse control: apply new contact evidence to delayed replies only.
    assess("reverse", f0, l1 * (1 - total(f0)[row]) / (1 - total(f1)[row]).clip(1e-12))
    # Fit early edges versus no reply among training reads without a late reply.
    for name in ["update", "full", "peer"]:
        x = np.c_[designs["update"], cache[name], left]
        z = rates(x, early, weights * (1 - total(late)))
        assess("fit_" + name, z * (1 - total(l0)[row]) / (1 + total(z)[row]), l0)
    keys = ["full", "first", "identity", "reverse", "keep_full", "keep_flash", "keep_hit", "fit_full", "fit_update"]
    tests = (
        [(key, "update") for key in keys]
        + [
            ("keep_full", key)
            for key in ["full", "first", "identity", "reverse", "keep_peer", "keep_flash", "keep_hit", "fit_full"]
        ]
        + [("fit_full", "fit_update"), ("fit_full", "fit_peer")]
    )
    return tests


if __name__ == "__main__":
    run(mix, "worldreplymix16")
