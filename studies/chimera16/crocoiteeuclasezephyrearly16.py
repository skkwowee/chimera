"""At 250 ms retain all survivors, including those who die before 500 ms."""

import numpy as np
from crocoiteeuclasezephyrnet16 import features, hazards, load, path, store


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        cache = dict(f)
    out = {}
    for tag in ("cue", "help"):
        hazards(b, a, cache, features(cache, 16, tag), 16, (32, 64, 96, 128), out, tag)
    np.savez(store("early"), **out)


if __name__ == "__main__":
    main()
