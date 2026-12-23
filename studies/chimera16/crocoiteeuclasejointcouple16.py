"""Counterfactual dependence check. Preserve each player's marginal.
Correlate survival of one projected duel, leaving all others independent."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasejointlaw16 import TEAM, events, pack
from crocoiteeuclasejointmix16 import MOVE, NET, probabilities
from crocoiteeuclasejointteam16 import NAMES, development, sample
from crocoiteeuclasepathpair16 import FILE as PAIR


def select(a, p, key):
    q, j, u, v = p["q"], p["j"], p["u"], p["v"]
    pair = (4 * q + j) * 100 + 10 * u + v
    flip = np.searchsorted(pair, (4 * q + j) * 100 + 10 * v + u)
    risk = p[key + "full"][:, 0]
    risk = (risk + risk[flip]) / 2
    clocks = 4 * q + j
    ix = np.flatnonzero(u < 5)
    ix = ix[np.lexsort((-risk[ix], clocks[ix]))]
    top = ix[np.unique(clocks[ix], return_index=True)[1]]
    np.testing.assert_array_equal(clocks[top], 4 * a["q"] + a["j"])
    lookup = 10 * a["k"] + a["u"]
    ref = 10 * np.arange(len(top))
    one = np.searchsorted(lookup, ref + u[top])
    two = np.searchsorted(lookup, ref + v[top])
    np.testing.assert_array_equal(a["u"][one], u[top])
    np.testing.assert_array_equal(a["u"][two], v[top])
    return one, two, risk[top]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(MOVE) as b, np.load(TEAM) as team, np.load(PAIR) as p:
        np.testing.assert_array_equal(a["s"], p["s"])
        meta = dict(r=z["r"][a["s"]])
        q = a["q"]
        y = team["y"][:, :9]
        for split in ("strict", "teams", "maps"):
            one, two, risk = select(a, p, split + "_")
            near, dead = probabilities(a, b, split)["motion"]
            independent = events(pack(a, near, dead))
            signs = []
            for h in (0.0, 1.0):
                x = near.copy()
                t = dead.copy()
                for who in (one, two):
                    x[who] *= (1 - h) / (1 - dead[who, None]).clip(1e-10)
                    t[who] = h
                signs.append(pack(a, x, t))
            # Bilinear extension of events() accepts a signed difference.
            effect = events(signs[1] - signs[0])
            first, second = dead[one], dead[two]
            both = first * second
            low = np.maximum(first + second - 1, 0) - both
            high = np.minimum(first, second) - both
            hit = a["dead"][one] & a["dead"][two]
            masks = dict(all=risk >= 0, hot=risk >= 0.4)
            groups = units(meta, np.repeat(q, 4), {k: np.repeat(v, 4) for k, v in masks.items()})
            duel = units(meta, q, masks)
            costs = {}
            deaths = {}
            for name, cov in dict(
                independent=low * 0, exclusive=low, negative=0.5 * low, strong=0.75 * low, positive=0.25 * high
            ).items():
                prob = independent + effect * np.repeat(cov, 4)[:, None]
                assert prob.min() > -1e-6 and prob.max() < 1 + 1e-6
                costs[name] = (prob - y) ** 2
                deaths[name] = ((both + cov - hit) ** 2)[:, None]
            score(rows, d, groups, split, "side", costs, NAMES[:9], "independent")
            score(rows, d, duel, split, "pair", deaths, ["both_dead"], "independent")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointcouple.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
