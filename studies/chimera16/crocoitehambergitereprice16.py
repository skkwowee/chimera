"""Separate early and delayed return kills. Average over three
exclusive events. Compare to direct and calibrated combat forecasts."""

import numpy as np
import pandas as pd
from crocoitehambergiteorder16 import FILE, OUT, ROUTE, development, panel, sample, score, units
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitekyaniteprice16 import context, g, m
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f, np.load(ROUTE) as b:
        s = a["s"]
        for h in (b, f):
            np.testing.assert_array_equal(h["s"], s)
        x = context(z, d, 32, s)[1]
        y = f["y"]
        sign = np.where(z["p"][s] < 5, -1.0, 1.0)
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {k: f[key + k] for k in ("direct", "combat", "calibrated")}
            bank = panel(a, b, split)
            for kind in ("timed", "single"):
                actual = a["y"].sum(1) * sign[:, None]
                if kind == "single":
                    actual = actual.sum(1, keepdims=True)
                width = actual.shape[1]
                states = np.zeros((len(s), width + 1))
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    xx, st = m.transform(x, train)
                    xt = st(x[test])
                    beta = m.logistic(np.c_[xx, 4 * actual[train]], y[train], penalty=120)
                    states[test] = expit((xt @ beta[:-width])[:, None] + sign[test, None] * np.r_[0, 4 * beta[-width:]])
                for k, p in bank.items():
                    mass = p.sum(1)
                    if kind == "single":
                        mass = mass.sum(1, keepdims=True)
                    if mass.shape[1] != width:
                        continue
                    pp[k + "_" + kind] = (np.c_[1 - mass.sum(1), mass] * states).sum(1)
            score(
                rows,
                d,
                groups,
                split,
                "round",
                {k: (p - y)[:, None] ** 2 for k, p in pp.items()},
                ["win"],
                "solo_timed",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergitereprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
