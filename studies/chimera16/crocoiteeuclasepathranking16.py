"""Equal-budget replay choice at every available clock. No future clock search."""

import numpy as np
import pandas as pd
from crocoiteeuclasepathscore16 import CAST, NET, OUT, development, sample, score, units
from crocoitespodumenelead16 import FILE as PRIOR


def rank(q, j, u, eligible, p):
    ix = np.flatnonzero(eligible)
    key = q * 4 + j
    ix = ix[np.lexsort((u[ix], -p[ix], key[ix]))]
    choice = ix[np.unique(key[ix], return_index=True)[1]]
    return choice


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(CAST) as b, np.load(PRIOR) as c:
        q, j, u, s, lag = a["q"], a["j"], a["u"], a["s"], a["lag"]
        for k in ("q", "j", "u", "s", "lag"):
            for f in (b, c):
                np.testing.assert_array_equal(a[k], f[k])
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            for col, target in enumerate(("delayed", "within")):
                models = dict(
                    raw=a[key + "full"],
                    wall=b[key + "full"],
                    quick=b[key + "quick"],
                    prior=c[key + "context"],
                    freeze=a[key + "freeze"],
                    wrong=a[key + "wrong"],
                    baseline=(a[key + "none"] + b[key + "none"]) / 2,
                    pooled=(a[key + "full"] + b[key + "full"]) / 2,
                )
                for scope, eligible in dict(all=q >= 0, blind=a["blind"], initial=(j == 0) & a["blind"]).items():
                    cost = {}
                    ref = None
                    for name, m in models.items():
                        p = m[:, col]
                        ix = rank(q, j, u, eligible, p)
                        if ref is None:
                            ref = ix
                        np.testing.assert_array_equal(q[ix] * 4 + j[ix], q[ref] * 4 + j[ref])
                        y = a["y"][ix, col]
                        cost[name] = np.c_[1 - y, (p[ix] - y) ** 2, p[ix] - y, ~((lag[ix] > 32) & (lag[ix] <= 64))]
                    groups = units(dict(r=z["r"][s]), q[ref], {scope: ref >= 0})
                    score(rows, d, groups, split, target, cost, ["miss", "brier", "bias", "miss_late"], "pooled")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathranking.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
