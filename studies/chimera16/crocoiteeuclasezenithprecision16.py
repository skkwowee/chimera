"""Compare movement, physical aim, wrong heading and short extrapolation for imminent contact."""

import numpy as np
from crocoiteeuclasezenithnet16 import features, hazards, load, path, prior, store


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(store("ray")) as f:
        r = dict(f)
    out = {}
    modes = dict(
        speed=["speed"],
        now=["speed", "now"],
        wrong=["speed", "wrong"],
        lag=["speed", "lag"],
        forward=["speed", "now", "forward"],
        react=["speed", "now", "react"],
    )
    for name, cols in modes.items():
        raw = np.dstack([features(d, 32, "cue")] + [r["32_" + tag] for tag in cols])
        hazards(b, a, d, raw, 32, (64,), out, name)
    np.savez(store("precision"), **out)


if __name__ == "__main__":
    main()
