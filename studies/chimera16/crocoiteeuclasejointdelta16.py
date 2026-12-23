"""Pair dependence adjustments for integrated winner forecasts."""

import numpy as np
from crocoiteeuclasejointcouple16 import MOVE, NET, PAIR, pack, probabilities, select


def adjust(split, site, value):
    with np.load(NET) as a, np.load(MOVE) as b, np.load(PAIR) as pair:
        one, two, risk = select(a, pair, split + "_")
        near, dead = probabilities(a, b, split)["motion"]
        ix = np.arange(len(site))
        ps = []
        for h in (0.0, 1.0):
            x = near.copy()
            d = dead.copy()
            for who in (one, two):
                x[who] *= (1 - h) / (1 - dead[who, None]).clip(1e-10)
                d[who] = h
            ps.append(pack(a, x, d)[ix, :, site])
        diff = ps[1] - ps[0]
        mass = diff[:, 0, :, None] * diff[:, 1, None, :]
        np.testing.assert_allclose(mass.sum((1, 2)), 0, atol=1e-7)
        effect = (value * mass.reshape(len(ix), -1)).sum(1)
        first, second = dead[one], dead[two]
        both = first * second
        return risk, effect * (np.maximum(first + second - 1, 0) - both), effect * (np.minimum(first, second) - both)
