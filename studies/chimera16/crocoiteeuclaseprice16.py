"""Fold-only forecasts integrating the identity of the next casualty.
Learn how that state changes odds versus an opening-only direct fit."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasechoice16 import FILE as CHOICE
from crocoiteeuclasescore16 import FILE, NET, OUT, development, group, sample
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitekyaniteprice16 import context, g, m
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b, np.load(CHOICE) as c, np.load(PRICE) as f:
        s = a["s"]
        for item in (b, c, f):
            np.testing.assert_array_equal(s, item["s"])
        opener = z["p"][s]
        v = b["v"].reshape(-1, 40)
        y = f["y"]
        x = context(z, d, 32, s)[1]
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))

        def board(p):
            casualty = group(p, v)
            return np.c_[
                1 - casualty.sum(1), casualty[np.arange(len(s)), opener], casualty[:, :5].sum(1), casualty[:, 5:].sum(1)
            ]

        def change(p):
            table = board(p)
            delta = table[:, 3] - table[:, 2]
            owner = table[:, 1] * np.where(opener < 5, -1, 1)
            return np.c_[delta, owner]

        def actors(pred):
            diff = np.where(c["u"] < 5, 1.0, -1.0)

            def total(t):
                return np.bincount(c["q"], weights=t * diff)

            return np.c_[total(pred[:, :, 5].mean(1)), total(pred[:, :, 6].mean(1)), total(pred[:, :, 3].sum(1))]

        actual = change(a["y"])
        action = actors(c["y"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {k: f[key + k] for k in ("direct", "combat", "mute")}
            masks = {}
            for mode in ("event", "base", "wrong", "vision", "solo"):
                p = a[key + mode].sum(2)
                masks[mode] = board(p)
            for mode in ("full", "mute", "wrong", "direct", "still"):
                values = actors(c[key + mode])
                if mode == "direct":
                    values[:, 2] = actors(c[key + "full"])[:, 2]
                masks["actor_" + mode] = values
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                beta = m.logistic(np.c_[xx, 4 * actual[train]], y[train], penalty=120)
                state = xt @ beta[:-2]
                sign = np.where(opener[test] < 5, -1, 1)
                side = 4 * beta[-2]
                owner = 4 * beta[-1]
                calm = expit(state)
                left = expit(state - side)
                right = expit(state + side)
                extra = expit(state + sign * (side + owner)) - expit(state + sign * side)
                coef = m.logistic(np.c_[xx, 4 * action[train]], y[train], penalty=120)
                for name, p in masks.items():
                    if name.startswith("actor"):
                        pred = expit(np.c_[xt, 4 * p[test]] @ coef)
                    else:
                        pred = (p[test] * np.c_[calm, extra, left, right]).sum(1)
                    pp.setdefault(name, np.zeros(len(s)))[test] = pred
            for ref in ("combat", "event", "actor_full"):
                score(rows, d, groups, split, ref, {k: (p - y)[:, None] ** 2 for k, p in pp.items()}, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
