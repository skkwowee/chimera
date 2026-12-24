"""Compare win, casualty, and victory corrections via a frozen no-trade price."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import wane
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("focus", store)
    h = read("signal", store)
    g = read("grid", store)
    price = read("price", wane)
    r = n["r"]
    i = np.arange(len(r))
    j = g["j"][i]
    multi = g["off"][i].any(1)
    death = g["delay"][i, j] <= 128
    y = b["win"][src]
    tags = ["now", "other", "old", "fixed", "moved", "both", "turn", "report", "swap"]
    tests = [("now", tag) for tag in tags[1:]] + [("report", "swap"), ("both", "report"), ("duel", "now")]
    for k, _, new in forecasts(b, src):
        err = {}
        value = price[k + "slack128"][:, 1] - price[k + "slack128"][:, 0]
        for tag in tags + ["duel", "base"]:
            v = q if tag in ["duel", "base"] else h
            prob = v[k + tag + "death"]
            delta = (prob - q[k + "basedeath"]) * value
            direct = v[k + tag + "win"]
            route = (q[k + "basewin"] + delta).clip(0, 1)
            blend = (new + 0.5 * delta).clip(0, 1)
            err[tag] = (np.c_[direct, prob, route, blend] - np.c_[y, death, y, y]) ** 2
        for scope, mask in dict(all=i >= 0, multi=multi).items():
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                k[:-1],
                err,
                tests + [("now", "base"), ("duel", "base")],
                ["win", "death", "route", "blend"],
            )
        args = {}
        for tag in ["now", "duel", "report", "both"]:
            v = q if tag == "duel" else h
            args[tag] = np.column_stack([(v[k + tag + "death"] - death) ** 2, (h[k + tag + "frame"] - death) ** 2])
        compare(
            rows,
            d,
            r,
            i >= 0,
            0,
            "weight",
            k[:-1],
            args,
            [("duel", "now"), ("report", "now"), ("both", "now")],
            ["round", "frame"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddletransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
