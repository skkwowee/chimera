"""Matched columns across training populations, tested on grid and survivor snapshots."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasespooldata16 import LAGS
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    q = read("pool", store)
    tags = ["basegridfit", "baselocal", "nowlocal", "nowgridfit", "nowquarter", "nowhalf", "nowtime"]
    tests = [("nowgridfit", tag) for tag in tags if tag != "nowgridfit"] + [
        ("nowlocal", "baselocal"),
        ("nowtime", "nowquarter"),
    ]
    for k, _, warp in forecasts(b, src):
        err = {tag: ((q[k + tag] - o["win"]) ** 2)[:, None] for tag in tags}
        for lag in LAGS:
            compare(rows, d, o["r"], o["core"] & (o["lag"] == lag), lag, "live", k[:-1], err, tests, ["win"])
        for name, mask in dict(
            all=o["core"], early=o["core"] & (o["lag"] <= 16), late=o["core"] & (o["lag"] >= 24)
        ).items():
            compare(rows, d, o["r"], mask, 0, name, k[:-1], err, tests, ["win"])
        y = b["win"][src]
        base = q[k + "nowgridfitgrid"]
        scores = {tag: ((q[k + tag + "grid"] - y) ** 2)[:, None] for tag in tags}
        scores["warp"] = ((warp - y) ** 2)[:, None]
        rest = []
        for tag in ["nowlocal", "nowquarter", "nowhalf", "nowtime"]:
            update = (warp + 0.5 * (q[k + tag + "grid"] - base)).clip(0, 1)
            scores[tag + "adj"] = ((update - y) ** 2)[:, None]
            rest.append((tag + "adj", "warp"))
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], scores, tests + rest, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespooltransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
