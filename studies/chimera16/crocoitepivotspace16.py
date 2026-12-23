"""Evaluate predicted loss of proximity and subsequent progress before a plant."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, branch, curves, m, setup
from crocoitepivotgap16 import FILE, development, g, opening, prepare, sample
from crocoitepivotscore16 import fit, score


def main():
    d = development()[0]
    z = sample()
    b, risk, code, sustained, entry, make = prepare(d, z)
    y = d.win.to_numpy()[b["r"]].astype(float)
    gap = code % 2
    advance = code // 2
    ix = opening(z)[1][risk]
    units = {"risk": (b["r"], lambda v: v)}
    rows = []
    for mask, name in ((gap > 0, "gap"), (gap == 0, "held"), (sustained, "sustained")):
        rows.append(
            dict(
                panel="count",
                scope="risk",
                design=name,
                n=mask.sum(),
                advance=advance[mask].sum(),
                entry=entry[mask].sum(),
                win=y[mask].mean(),
            )
        )
    with np.load(FILE) as f, np.load(BASE) as h:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            prior = curves(h, setup(z)[0], split)["prior"][ix]
            bank = curves(f, b, split)
            net = bank.pop("direct")[:, 0]
            x = make("full")
            direct = fit(x, y, cv)
            for key in ("full", "local", "base", "wrong", "still"):
                a = fit(make(key), gap.astype(float), cv)
                v = fit(make(key), advance.astype(float), cv)
                bank["product_" + key] = np.c_[(1 - a) * (1 - v), a * (1 - v), (1 - a) * v, a * v]
            w = branch(x, y, np.ones(len(y)), code, 4, cv)
            pred = dict(prior=prior, direct=direct, net=net)
            err = {}
            for k, p in bank.items():
                mix = (p * w).sum(1)
                pred[k] = (prior + mix - direct).clip(0, 1)
                err[k] = np.c_[
                    ((p - np.eye(4)[code]) ** 2).sum(1),
                    (p[:, 1] + p[:, 3] - gap) ** 2,
                    (p[:, 2] + p[:, 3] - advance) ** 2,
                    (p[:, 3] - (code == 3)) ** 2,
                ]
            for ref in ("full", "product_full"):
                score(rows, d, units, split, "joint_" + ref, err, ["sum", "gap", "advance", "both"], ref)
            score(
                rows, d, units, split, "price", {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, ["win"], "prior"
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotspace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
