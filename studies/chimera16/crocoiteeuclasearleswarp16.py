"""Reproduce Warp including both clipping operations. Substitute at the same locations."""

import numpy as np
from crocoiteeuclasenimesfit16 import pop
from crocoiteeuclaseweftinfluence16 import cant, cleat, read, wane, warp


def correction():
    sweep = read("constrain", warp)
    base = read("shrink", cleat)
    q = read("team", cant)
    risk = read("risk", cant)
    law = read("law", wane)
    raw = read("risk", wane)
    price = read("price", wane)
    anchor = read("value", pop)

    def parts(k):
        delta = (
            (q[k + "one"] - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]
        ).sum(1)

        def apply(x):
            old = (base[k + "3"] + x).clip(0, 1)
            return ((sweep[k + "rich1"] + old + x) / 2).clip(0, 1)

        np.testing.assert_allclose(apply(delta), anchor[k + "warp"], atol=1e-9)
        return delta, apply

    return parts
