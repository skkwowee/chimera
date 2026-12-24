"""Price at every available read and compare the same fixed survivors across clocks."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasespooldata16 import LAGS
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    f = read("field", store)
    p = read("apply", store)
    r = o["r"]
    y = o["win"]
    tags = ["base", "now", "old", "pre", "fixed", "swap", "side"]
    tests = [("now", tag) for tag in tags if tag != "now"]
    for k, _, _ in folds(b, o["src"]):
        errors = {}
        for tag in tags:
            codes = ((p[k + tag + "mass"] - np.eye(4)[f["code"]]) ** 2).sum(1)
            errors[tag] = np.c_[codes, (p[k + tag + "direct"] - y) ** 2, (p[k + tag + "chain"] - y) ** 2]
        for lag in LAGS:
            live = o["core"] & (o["lag"] == lag)
            compare(rows, d, r, live, lag, "live", k[:-1], errors, tests, ["sides", "win", "integrated"])
        for last in [32, 64]:
            ids = o["event"][o["core"] & (o["lag"] == last)]
            prior = {}
            for lag in LAGS:
                if lag > last:
                    continue
                sel = np.isin(o["event"], ids) & (o["lag"] == lag)
                np.testing.assert_array_equal(ids, o["event"][sel])
                prior[str(lag)] = np.c_[errors["now"][sel, 1:], errors["base"][sel, 1], errors["old"][sel, 1]]
                if lag:
                    compare(
                        rows,
                        d,
                        r[sel],
                        sel[sel],
                        lag,
                        "through" + str(last),
                        k[:-1],
                        prior,
                        [(str(lag), "0")],
                        ["direct", "integrated", "route", "frozen"],
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespoolscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
