"""Transfer the four-component player-state model to excluded maps and teams."""

from ablate15 import transform
from scene15 import main

MODES = ("full", "xyz", "shortxyz", "short")


def inputs(original, mode):
    c, x, live = transform(original, "xyz") if mode.endswith("xyz") else original
    return c, x[:, -1:] if mode.startswith("short") else x, live


if __name__ == "__main__":
    main("mapscene", MODES, map_transform=inputs)
