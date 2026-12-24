"""Separate the chance a T remains at first touch from the value of that branch."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    s = read("access", store)
    g = read("gate", store)
    q = read("contest", store)
    j = np.arange(len(src))
    r = n["r"]
    hit = s["who"][j] >= 0
    contact = s["contact"][j]
    won = b["win"][src] == 0
    tests = [("now", tag) for tag in ["base", "line", "old", "fake"]] + [("line", "base")]
    for k, _, warp in forecasts(b, src):
        err = {}
        sub = {}
        for tag in ["base", "line", "now", "old", "fake"]:
            key = k + tag
            p = q[key + "contact"]
            convert = p * q[key + "fight"] + (1 - p) * q[key + "clear"]
            chain = g[k + "routetap"] * convert
            win = q[key + "win"]
            blend = (1 - warp + 0.5 * (win - q[k + "basewin"])).clip(0, 1)
            err[tag] = (np.c_[win, chain, blend, g[k + "routetap"] * p] - np.c_[won, won, won, contact]) ** 2
            sub[tag] = (np.c_[p, convert] - np.c_[contact, won]) ** 2
        compare(rows, d, r, j >= 0, 0, "all", k[:-1], err, tests, ["direct", "chain", "blend", "contested"])
        compare(rows, d, r, hit, 0, "given", k[:-1], sub, tests, ["contact", "convert"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttlewatchscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
