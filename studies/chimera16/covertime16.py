"""Preserve sight exposure and match coefficient regularization when removing temporal order."""

import numpy as np
from covervalue16 import main


def recipes(h, support):
    yield "direct", None
    old = support[..., [0, 1, 4, 5]]
    new = support[..., [2, 3, 6, 7]]
    avg = (old + new) * 0.5
    yield "mean_twice", np.dstack([avg, avg])
    for seed in (17, 41, 97):
        flip = np.random.default_rng(seed).integers(2, size=(len(h), 1, 1)).astype(bool)
        first = np.where(flip, old, new)
        last = np.where(flip, new, old)
        np.testing.assert_array_equal(first + last, old + new)
        yield f"swap{seed}", np.dstack([first, last])


if __name__ == "__main__":
    main(recipes, "covertime")
