"""Condition round prices on trade timing and responder survival.
Integrate uncertain paths using only held forecasts."""

import numpy as np
import pandas as pd
from crocoitekornerupinevalue16 import FILE, OUT, development, models, sample, score, units
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitekyaniteprice16 import context, g, m
from scipy.special import expit


def collapse(p, kind):
    if kind == "single":
        return p.sum((1, 2))[:, None]
    if kind == "joint":
        return p.sum(1)
    if p.shape[2] == 2:
        return p.sum(1)
    return p.reshape(-1, 4, 2, 2).sum((1, 2 if kind == "safe" else 3))


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f:
        s = a["s"]
        np.testing.assert_array_equal(s, f["s"])
        x = context(z, d, 32, s)[1]
        y = f["y"]
        sign = np.where(z["p"][s] < 5, -1.0, 1.0)
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {k: f[key + k] for k in ("direct", "combat", "calibrated")}
            bank = models(a, split)
            for kind in ("joint", "single", "safe", "time"):
                actual = collapse(a["y"], kind) * sign[:, None]
                width = actual.shape[1]
                states = np.zeros((len(s), width + 1))
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    xx, st = m.transform(x, train)
                    xt = st(x[test])
                    beta = m.logistic(np.c_[xx, 4 * actual[train]], y[train], penalty=120)
                    states[test] = expit((xt @ beta[:-width])[:, None] + sign[test, None] * np.r_[0, 4 * beta[-width:]])
                for k, p in bank.items():
                    if p.shape[2] != 4 and kind != "single" and k != kind:
                        continue
                    mass = collapse(p, kind)
                    pp[k + "_" + kind] = (np.c_[1 - mass.sum(1), mass] * states).sum(1)
            score(
                rows,
                d,
                groups,
                split,
                "round",
                {k: (p - y)[:, None] ** 2 for k, p in pp.items()},
                ["win"],
                "cover_joint",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupineprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
