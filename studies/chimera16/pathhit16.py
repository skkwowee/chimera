"""Forecast damage from fractional exposure under independent movement alternatives."""

import numpy as np
from competition16 import degrees
from firstrike16 import I, J
from history16 import OUT
from projecthit16 import main, recipes


def build(h):
    valid, models = recipes(h)
    base = models["speed"]
    del models
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    aim = np.exp(-degrees(h[:, -1])[:, I, J] / 10)
    shield = np.load(OUT / "pastview-local.npz")["smoke"][:, -1, I, J]
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1, I, J].any(-1)

    def augment(v):
        return np.dstack([base, v, v * aim[..., None], v * shield[..., None], v * blocked[..., None]]).astype("f")

    def vote(x):
        return x.mean((-1, -2), dtype=np.float32)

    return valid, dict(
        grid=augment(vote(grid[:, :, 0])),
        reverse=augment(vote(grid[:, :, 1])),
        straight=augment(grid[:, :, 0, :, 1, 1]),
    )


if __name__ == "__main__":
    main(build, "pathhit")
