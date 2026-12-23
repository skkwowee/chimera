"""First half-second event risk with transition, travel, support and utility controls."""

import numpy as np
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclasezephyrnet16 import features, hazards, load, path, store


def blocks(b, data):
    raw = features(data, 32, "cue")
    motion = data["32_motion"]
    cover = data["32_cover"]
    prior = data["32_utility"]
    extra = np.dstack([data["32_flash"], data["32_recover"]])
    alt = rotate(b["alive"])
    row = np.arange(len(alt))[:, None]
    other = V * 5 + alt[:, G] % 5
    yield "cover", np.dstack([raw, motion, cover])
    yield "line", np.dstack([raw, motion, cover, prior])
    yield "recovery", np.dstack([raw, motion, cover, prior, extra])
    yield "swap", np.dstack([raw, motion, cover, prior, extra[row, other]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        cache = dict(f)
    out = {}
    for tag, x in blocks(b, cache):
        hazards(b, a, cache, x, 32, (64,), out, tag)
    np.savez(store("veil"), **out)


if __name__ == "__main__":
    main()
