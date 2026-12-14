"""Verify tree design invariance to global coordinate changes and roster permutations."""

import numpy as np
import pandas as pd
from features14 import make_blocks
from group_trees14 import social_block
from local_trees14 import extend_local
from search14 import design


def matrix(d, h, r):
    b = make_blocks(d, h, r)
    b["social"] = social_block(d, h)
    extend_local(b, d, h, r)
    return design(b, "local")


def main():
    rng = np.random.default_rng(14)
    h = rng.normal(size=(4, 17, 10, 14)).astype("float32")
    h[..., 5] = 100
    h[..., 9] = 2
    h[..., 13] = 0
    h[:, 6:, 2, 5] = 0
    h[..., 3] *= 90
    h[..., :3] *= 100
    d = pd.DataFrame(dict(map=["mirage"] * 4, seconds=15, round=3))
    r = rng.random(size=(4, 17, 10, 4)).astype("float32")
    expected = matrix(d, h, r)
    order = [1, 4, 3, 2, 0, 6, 5, 7, 9, 8]
    np.testing.assert_allclose(matrix(d, h[:, :, order], r[:, :, order]), expected, rtol=1e-5, atol=1e-5)
    other = h.copy()
    other[..., 0] = -h[..., 1] + 300
    other[..., 1] = h[..., 0] - 200
    other[..., 3] += 90
    d["map"] = "inferno"
    np.testing.assert_allclose(matrix(d, other, r), expected, rtol=1e-5, atol=1e-5)
    print("Local design rotation, translation, map and player-order checks passed")


if __name__ == "__main__":
    main()
