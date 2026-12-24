"""Evaluate initiation, conversion, near-term access and direct round prediction separately."""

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
    q = read("gate", store)
    r = n["r"]
    j = np.arange(len(r))
    hit = s["who"][j] >= 0
    soon = s["delay"][j] <= 256
    won = b["win"][src] == 0
    tags = ["route", "space", "move", "wrong", "pressure", "gaze", "team"]
    tests = [(tag, "route") for tag in tags[1:]] + [
        ("move", "space"),
        ("move", "wrong"),
        ("team", "move"),
        ("gaze", "move"),
    ]
    for k, _, warp in forecasts(b, src):
        err = {}
        conversion = {}
        values = {}
        for tag in tags:
            key = k + tag
            tap = q[key + "tap"]
            convert = q[key + "convert"]
            direct = q[key + "direct"]
            chain = tap * convert
            fresh = (1 - warp + chain - q[k + "routetap"] * q[k + "routeconvert"]).clip(0, 1)
            err[tag] = (np.c_[tap, q[key + "soon"], chain, direct, fresh] - np.c_[hit, soon, won, won, won]) ** 2
            conversion[tag] = ((convert - won) ** 2)[:, None]
            values[tag] = chain
            values[tag + "direct"] = direct
        compare(rows, d, r, j >= 0, 0, "grid", k[:-1], err, tests, ["initiate", "soon", "chain", "direct", "adjust"])
        compare(rows, d, r, hit, 0, "given", k[:-1], conversion, tests, ["convert"])
        values["warp"] = 1 - warp
        values = {key: ((p - won) ** 2)[:, None] for key, p in values.items()}
        pairs = [(tag, tag + "direct") for tag in tags] + [(tag, "warp") for tag in tags]
        compare(rows, d, r, j >= 0, 0, "win", k[:-1], values, pairs, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttleresult.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
