"""Does cover change the next two seconds and does its prediction transfer to victory?"""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("focus", store)
    g = read("grid", store)
    r = n["r"]
    i = np.arange(len(r))
    j = g["j"][i]
    multi = g["off"][i].any(1)
    death = g["delay"][i, j] <= 128
    tags = [
        "base",
        "space",
        "current",
        "old",
        "right",
        "actual",
        "prior",
        "duel",
        "assist",
        "before",
        "wrong",
        "split",
        "pressure",
    ]
    tests = (
        [(tag, "base") for tag in tags[1:]]
        + [("current", "space"), ("current", "old"), ("actual", "prior"), ("actual", "space")]
        + [("assist", tag) for tag in ["duel", "wrong", "split", "before"]]
    )
    for k, _, new in forecasts(b, src):
        err = {}
        for tag in tags:
            p = q[k + tag + "win"]
            blend = (new + 0.5 * (p - q[k + "basewin"])).clip(0, 1)
            err[tag] = (np.c_[p, q[k + tag + "death"], blend] - np.c_[b["win"][src], death, b["win"][src]]) ** 2
        for scope, mask in dict(all=i >= 0, multi=multi).items():
            compare(rows, d, r, mask, 0, scope, k[:-1], err, tests, ["win", "death", "blend"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddlepaired.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
