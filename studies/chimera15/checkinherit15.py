"""Synthetic controls for the rolling gate and same-side location labels."""

import numpy as np
from inherit15 import labels
from quietgate15 import gate


def main():
    h = np.zeros((6, 17, 10, 14))
    h[..., 5] = 100
    h[..., 0] = np.arange(10) * 1000
    f = np.zeros((6, 17, 10, 1))
    f[1, 5, 1, 0] = 1
    f[2, 6, 1, 0] = 1
    h[3, 9:, 1, 5] = 90
    h[4, -1, :, 13] = 1
    h[5, :, 1, 5] = 0
    np.testing.assert_array_equal(gate(h, f), [True, True, False, False, False, False])
    x = h[:, -1].copy()
    x[1, 1, 0] = 300
    y = x.copy()
    y[:, 0, 0] = -400
    y[:, 1, 0] = 399
    y[2, 1, 0] = 400
    y[2, 5, 0] = 300
    y[3, 0, 5] = 0
    y[4, 0, 0] = -399
    np.testing.assert_array_equal(
        labels(x, y)[:, 0], [[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    print("Prefix and occupancy controls passed")


if __name__ == "__main__":
    main()
