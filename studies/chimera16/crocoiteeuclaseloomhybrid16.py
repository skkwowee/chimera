"""Keep two-sided mass from a separate motion window. No fitting on predictions."""

import numpy as np
import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewanelaw16 import S, losses


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


B = S.min(1) > 0


def splice(short, long):
    z = short.copy()
    z[:, B] = long[:, B]
    z[:, ~B] *= long[:, ~B].sum(1, keepdims=True) / short[:, ~B].sum(1, keepdims=True)
    return z


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    q = read("team", cant)
    old = read("team", flint)
    price = read("price", wane)
    raw = read("risk", wane)
    risk = read("risk", cant)
    law = read("law", wane)
    base = read("shrink", cleat)
    y = b["win"][src]
    observed = losses(f, 128)
    truth = np.arange(9) == (observed @ np.array([3, 1]))[:, None]
    mask = (S[None] > count[:, None]).any(2)
    for k, _, _ in folds(b, src):
        one = q[k + "one"]
        eight = old[k + "both"]
        opts = dict(
            one=one,
            eight=eight,
            half=(one + eight) / 2,
            hybrid=splice(one, eight),
            reverse=splice(eight, one),
            four=splice(one, q[k + "four"]),
        )
        err = {}
        for tag, p in opts.items():
            assert np.all(p[mask] == 0)
            np.testing.assert_allclose(p.sum(1), 1)
            delta = ((p - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]).sum(
                1
            )
            win = (base[k + "3"] + delta).clip(0, 1)
            err[tag] = np.c_[
                ((p - truth) ** 2).sum(1),
                (p[:, 0] - truth[:, 0]) ** 2,
                (p[:, B].sum(1) - truth[:, B].sum(1)) ** 2,
                (win - y) ** 2,
            ]
        for scope, m in dict(all=r >= 0, multi=count.min(1) > 1, equal=count[:, 0] == count[:, 1]).items():
            compare(
                rows,
                d,
                r,
                m,
                0,
                scope,
                k[:-1],
                err,
                [("hybrid", t) for t in opts if t != "hybrid"],
                ["joint", "none", "both", "win"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomhybrid.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
