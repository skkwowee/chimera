"""Separate current team geometry, group activity and route summaries on unseen maps."""

from ablate15 import transform
from transfer15 import main

DROP = {
    "allies": (*range(19, 25), *range(36, 45)),
    "opponents": (*range(25, 31), *range(45, 54)),
    "routes": (*range(31, 35), 63, 64, 74, 75),
    "geometry": tuple(range(19, 31)),
    "movement": (*range(15, 19), 37, 42, 43, 46, 51, 52, 54, 59, 60, 61, 65, 70, 71, 72),
    "orientation": (3, 4, 5, 44, 53, 55, 66),
}


def mask(inputs, name):
    c, x, live = transform(inputs, "xyz")
    x[..., list(DROP[name])] = 0
    return c, x, live


if __name__ == "__main__":
    main({k: (1, True) for k in DROP}, prefix="maproles", transform=mask)
