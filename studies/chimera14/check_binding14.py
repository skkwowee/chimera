"""Check roster symmetry, changing role assignment, and missing players."""

import numpy as np
from binding14 import features


def main():
    h = np.zeros((1, 17, 10, 14))
    h[..., 5] = 100
    h[..., 0] = np.arange(10) * 300
    h[:, -1, 0, 0] += 250
    h[:, -1, 4, 0] -= 250
    r = np.zeros((1, 17, 10, 4))
    a = features(h, r)
    perm = [4, 1, 2, 3, 0, 8, 7, 9, 6, 5]
    b = features(h[:, :, perm], r[:, :, perm])
    for u, v in zip(a, b, strict=True):
        np.testing.assert_allclose(u, v, atol=1e-10)
    reverse = h.copy()
    reverse[:, -1, :, 0] = 2 * h[:, -5, :, 0] - h[:, -1, :, 0]
    c = features(reverse, r)
    for i in [0, 1]:
        np.testing.assert_allclose(a[i], c[i])
    assert not np.allclose(a[2], c[2])
    h[:, :, 1:5, 5] = 0
    h[:, :, 6:, 5] = 0
    d = features(h, r)
    np.testing.assert_allclose(d[1], d[2])
    h[:, :, 1:5, 0] = 9000
    for u, v in zip(d, features(h, r), strict=True):
        np.testing.assert_allclose(u, v)
    print("Roster symmetry, motion reassignment, singletons and inactive slots passed")


if __name__ == "__main__":
    main()
