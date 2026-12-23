"""Align opening pose and sight arrays by tick, including +32 overlap."""

import numpy as np


def aligned(z, s, c):
    target = np.arange(0, 32, 8)
    np.testing.assert_array_equal(z["off"][4:8], target)
    np.testing.assert_array_equal(c["s"], s)
    index = np.searchsorted(z["hs"], np.r_[target, 32])
    np.testing.assert_array_equal(z["hs"][index], np.r_[target, 32])
    line = c["line"]
    np.testing.assert_array_equal(z["view"][s, index[-1]], line[:, 0])
    return np.concatenate([z["view"][s][:, index[:-1]], line], axis=1)
