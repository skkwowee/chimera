"""Fit direct 250 ms pair risks through the original deadline alongside time-sliced hazards."""

import numpy as np
from crocoiteeuclasezephyrnet16 import OUT, features, hazards, load, path
from crocoiteeuclasezephyrnet16 import store as prior


def store(key):
    return OUT / ("crocoiteeuclasezenith" + key + "-local.npz")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        d = dict(f)
    out = {}
    for tag in ("cue", "help", "shuffle", "stale", "move", "cover"):
        x = features(d, 16, tag if tag not in ("move", "cover") else "cue")
        if tag in ("move", "cover"):
            x = np.dstack([x, d["16_motion"]])
        if tag == "cover":
            x = np.dstack([x, d["16_cover"], d["16_flash"], d["16_utility"]])
        hazards(b, a, d, x, 16, (128,), out, tag)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
