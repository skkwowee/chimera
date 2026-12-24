"""Synthetic tests for first-hit time bounds, role swaps and legitimate trades."""

import numpy as np
import torch
from worlddirected16 import Directed, shuffle
from worldedges16 import from_events


def main():
    # Each tuple is (round, tick, actor, victim, firearm, kind, damage).
    events = np.array(
        [
            [0, 100, 0, 5, 1, 0, 12],
            [0, 101, 0, 5, 0, 0, 12],
            [0, 102, 0, 5, 1, 0, 24],
            [0, 102, 0, 5, 1, 0, 10],
            [0, 103, 0, 5, 1, 1, 0],
            [0, 104, 6, 0, 1, 0, 100],
            [0, 104, 6, 0, 1, 1, 0],
            [1, 228, 5, 0, 1, 0, 50],
            [1, 228, 6, 1, 1, 0, 50],
            [1, 229, 5, 0, 1, 1, 0],
            [1, 229, 1, 5, 1, 1, 0],
            [2, 229, 5, 0, 1, 0, 50],
            [3, 101, 0, 5, 1, 0, 50],
            [3, 102, 0, 5, 1, 1, 0],
            [3, 103, 6, 1, 1, 1, 0],
            [3, 230, 6, 0, 1, 1, 0],
        ]
    )
    live = np.ones((4, 10), bool)
    y = from_events(np.arange(4), live, np.full(4, 100), events[::-1].T)
    np.testing.assert_array_equal(y[0, 0], [1, 1, 1, 1])
    np.testing.assert_array_equal(y[1, 25], [0.5, 0, 1, 0])
    np.testing.assert_array_equal(y[1, 31], [0.5, 0, 0, 0])
    assert y[2, 50, 0] == 1
    np.testing.assert_array_equal(y[3, 0], [1, 0, 1, 0])
    moved = shuffle(y, live)
    assert moved[0, 6, 0] == 1
    for s in [slice(0, 25), slice(25, 50)]:
        np.testing.assert_array_equal(y[:, s].sum(1), moved[:, s].sum(1))
    net = Directed(1, (12, 16, 11, 43), "directed")
    m = torch.zeros(1, 1, 10, device="cuda")
    m[:, :, [1, 8]] = 1
    z = torch.randn(1, 1, 10, 24, device="cuda")
    e = torch.randn(1, 1, 10, 10, 11, device="cuda")
    _, p = net.directed(z, e, m, m[:, :, 0])
    assert torch.where(p[0, 0, :, 0] > 0)[0].tolist() == [8, 41, 50]
    assert not p[..., 1].any() and not p[..., 3].any()
    print("All synthetic interaction checks passed")


if __name__ == "__main__":
    main()
