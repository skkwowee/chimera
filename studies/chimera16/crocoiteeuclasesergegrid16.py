"""Scheduled state. Removal differences for any possible first and traded loss."""

import numpy as np
from crocoiteeuclasesergeremove16 import rotate, store
from crocoiteeuclaseweavedata16 import heddle, read
from crocoiteeuclaseweavedata16 import store as weave


def main():
    h = read("data", weave)
    g = read("grid", heddle)
    live = g["live"]
    path = g["path"]
    reach = np.exp(-path / 500)
    x = h["x"][:, -1]
    hp = x[:, :, 0] / 100
    kit = h["kit"]
    gear = h["gear"]
    side = np.where(np.arange(10) < 5, 1, -1)
    count = live.reshape(-1, 2, 5).sum(2)
    scarce = side / np.repeat(count, 5, axis=1)
    actual = live & ((np.arange(10) == h["victim"][:, None]) | (np.arange(10) == h["actor"][:, None]))
    np.testing.assert_array_equal(actual.sum(1), 2 * h["yes"])

    def top(active):
        raw = (active * reach).reshape(-1, 2, 5)
        lead = np.sort(raw, axis=2)[:, :, -2:]
        return lead[:, 0] - lead[:, 1]

    base = top(live)
    deltas = []
    for j in range(10):
        a = live.copy()
        a[:, j] = False
        deltas.append(base - top(a))
    delta = np.stack(deltas, 1)
    np.testing.assert_allclose(delta[~live], 0)
    other = rotate(live)
    wrong = delta[np.arange(len(live))[:, None], other]
    resources = side[None, :, None] * np.stack([hp, kit, gear], 2)
    states = dict(
        scarce=scarce[:, :, None], resources=resources, access=delta, other=wrong, near=(side * reach)[:, :, None]
    )
    np.savez(store("grid"), **states)


if __name__ == "__main__":
    main()
