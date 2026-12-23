"""Fold-only round odds conditional on a return kill and the number
of casualties among the four reacting teammates."""

import numpy as np
import pandas as pd
from crocoitehambergitevalue16 import FILE, LOCAL, OUT, development, pack, sample, score, units
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitekyaniteprice16 import context, g, m
from scipy.special import expit


def mixture(risk, loss):
    prob = np.ones((len(loss), 1))
    for p in loss.T:
        prob = np.pad(prob * (1 - p[:, None]), ((0, 0), (0, 1))) + np.pad(prob * p[:, None], ((0, 0), (1, 0)))
    return np.c_[prob * (1 - risk[:, None]), prob * risk[:, None]]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f, np.load(LOCAL) as b:
        s = a["s"]
        for h in (b, f):
            np.testing.assert_array_equal(h["s"], s)
        x = context(z, d, 32, s)[1]
        y = f["y"]
        sign = np.where(z["p"][s] < 5, -1.0, 1.0)
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))
        counts = np.tile(np.arange(5), 2)
        returned = np.repeat(np.arange(2), 5)

        def route(p):
            rates = pack(p)
            return mixture(rates[:, 0], p[:, 2].reshape(-1, 4))

        def channel(p):
            pooled = p.mean(1)
            risk = pooled[:, 4].reshape(-1, 4).sum(1).clip(0, 1)
            return mixture(risk, pooled[:, 5].reshape(-1, 4))

        truth = route(a["y"])
        targets = np.c_[returned, counts]
        actual = sign[:, None] * (truth @ targets)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            states = np.zeros_like(truth)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                beta = m.logistic(np.c_[xx, 4 * actual[train]], y[train], penalty=120)
                states[test] = expit((xt @ beta[:-2])[:, None] + sign[test, None] * (targets @ (4 * beta[-2:])))
            pp = {k: f[key + k] for k in ("direct", "combat", "calibrated")}
            for name in ("full", "base", "wrong", "mute", "solo", "still", "direct", "reverse"):
                pp["pair_" + name] = (states * route(a[key + name])).sum(1)
            for name in ("self", "relay", "shot", "step", "sound", "spectator", "wrong"):
                pp["actor_" + name] = (states * channel(b[key + name])).sum(1)
            for ref in ("pair_full", "combat"):
                score(rows, d, groups, split, ref, {k: (p - y)[:, None] ** 2 for k, p in pp.items()}, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
