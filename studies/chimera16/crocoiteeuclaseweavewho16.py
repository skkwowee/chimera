"""Compare identity-specific reply probabilities with matched controls and scored transfers."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweavethird16 import TAGS
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", store)
    z = read("features", store)
    q = read("return", store)
    r = n["r"]
    j = np.arange(len(r))
    who = h["responder"][j]
    yes = who >= 0
    allow = np.zeros(len(h["r"]), bool)
    allow[h["i"][z["yes"] & z["allow"]]] = True
    mask = allow[j]
    tests = [("now", v) for v in TAGS if v != "now"] + [("sound", "other"), ("space", "pair")]
    for k, _, warp in forecasts(b, src):
        given = {}
        full = {}
        for tag in TAGS:
            p = q[k + tag + "given"]
            first = who[:, None] % 5 == np.arange(5)
            risk = p.sum(1)
            y = first & yes[:, None]
            err = (risk - yes) ** 2
            given[tag] = np.c_[err, err + ((p - y) ** 2).sum(1)]
            p = q[k + tag + "all"]
            risk = p.sum(1)
            err = (risk - yes) ** 2
            value = q[k + tag + "win"]
            blend = (warp + 0.5 * (value - q[k + "pairwin"])).clip(0, 1)
            full[tag] = np.c_[
                err,
                err + ((p - (who[:, None] == np.arange(10))) ** 2).sum(1),
                (value - h["win"][j]) ** 2,
                (blend - h["win"][j]) ** 2,
            ]
        compare(rows, d, r, mask, 0, "given", k[:-1], given, tests, ["reply", "identity"])
        compare(rows, d, r, j >= 0, 0, "all", k[:-1], full, tests, ["reply", "identity", "win", "blend"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavewho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
