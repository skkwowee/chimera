"""Test poststratifying count probabilities on predicted any and both loss events."""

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


def mass(p, double, first=None):
    z = p.copy()
    z[:, B] *= double[:, None] / p[:, B].sum(1, keepdims=True)
    if first is None:
        z[:, ~B] *= (1 - double[:, None]) / p[:, ~B].sum(1, keepdims=True)
    else:
        one = (S.min(1) == 0) & (S.max(1) > 0)
        z[:, one] *= (first - double)[:, None] / p[:, one].sum(1, keepdims=True)
        z[:, 0] = 1 - first
    assert (z >= 0).all()
    return z


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    z = read("branch", store)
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
        first = z[k + "oneany"]
        double = first * z[k + "eightcond"]
        opts = dict(
            one=one,
            eight=eight,
            hybrid=splice(one, eight),
            chain=mass(one, double),
            full=mass(one, double, first),
            simple=mass(one, first * z[k + "onecond"], first),
            direct=mass(one, z[k + "eightdouble"]),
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
                [("full", t) for t in opts if t != "full"] + [("chain", "one"), ("chain", "hybrid")],
                ["joint", "none", "both", "win"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomtransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
