"""Verify prefix equivalence, isolation and exact half-second accumulation."""

import numpy as np
import pandas as pd
from history14 import prior


def main():
    d = pd.DataFrame(dict(series=1, demo="m", round=[1, 1, 1, 1, 2], seconds=[10, 15, 20, 30, 10]))
    h = np.zeros((len(d), 17, 10, 14), np.float32)
    h[..., 5] = 100
    for i, t in enumerate(d.seconds):
        clock = t + np.arange(-16, 1) / 2
        h[i, :, :, 0] = clock[:, None]
        h[i, :, :, 13] = (clock >= 7)[:, None]
        h[i, clock >= 9, 0, 5] = 0
    p = prior(d, h)
    np.testing.assert_allclose(p[:, 0], [3.5, 8.5, 13.5, 8, 3.5])
    np.testing.assert_allclose(p[:3, 4], [1, 6, 11])
    np.testing.assert_allclose(p[:, 13], [40, 65, 90, 40, 40])
    for n in range(1, len(d)):
        np.testing.assert_array_equal(prior(d[:n], h[:n]), p[:n])
    order = [4, 2, 0, 3, 1]
    np.testing.assert_array_equal(prior(d.iloc[order], h[order]), p[order])
    print("Prefix, time gap, reset, row order and overlapping history checks passed")


if __name__ == "__main__":
    main()
