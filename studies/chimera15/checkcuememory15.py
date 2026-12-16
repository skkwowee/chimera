"""Check temporal causality and teammate order in the cue response summaries."""

import sys

import numpy as np
from checkduration15 import main
from cuememory15 import MODES, make


def check():
    rng = np.random.default_rng(15)
    h = rng.normal(size=(10, 17, 10, 14)).astype(np.float32)
    h[..., 5] = 100
    s = (rng.random((10, 17, 10, 4)) < 0.15).astype(np.float32)
    order = [2, 0, 3, 1, 4, 6, 8, 7, 5, 9]
    for key in MODES:
        full = make(h, s, key)
        later = h.copy()
        later[:, 10:] = 0
        removed = s.copy()
        removed[:, 10:] = 0
        np.testing.assert_array_equal(full[:, :10], make(later, removed, key)[:, :10])
        if key != "peer":
            np.testing.assert_allclose(full[:, :, order], make(h[:, :, order], s[:, :, order], key), atol=1e-6)
        np.testing.assert_array_equal(make(h, s * 0, key), np.zeros_like(full))
    print("Cue prefix and slot controls passed")


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main(
            "cuememory",
            MODES,
            [("zero", k) for k in MODES[1:]] + [(k, "response") for k in ("peer", "memory", "current", "other")],
        )
