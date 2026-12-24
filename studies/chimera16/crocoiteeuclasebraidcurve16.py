"""Assess direct, integrated and half-correction scores across kill clocks."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, store
from crocoiteeuclasebraidfit16 import data
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():

    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    p = read("horizon", store)
    grid = read("grid", store)
    rows = []
    for k, _, warp in forecasts(b, src):
        direct = grid[k + "nowdirect"]

        def loss(pred, warp=warp, direct=direct):
            return (np.c_[pred, (warp + 0.5 * (pred - direct)).clip(0, 1)] - y[:, None]) ** 2

        values = {key[len(k) :]: loss(p[key]) for key in p if key.startswith(k)}
        tests = [(tag, "direct") for tag in values]
        for t in ["64", "128", "192", "256"]:
            tests.extend([(t + name, t + "plain") for name in ["clock", "second", "two"]])
        values["direct"] = loss(direct)
        values["mean"] = loss(np.mean([p[key] for key in p if key.startswith(k)], 0))
        tests.append(("mean", "direct"))
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], values, tests, ["win", "adjust"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidcurve.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
