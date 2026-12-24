"""Compare named trader probabilities given a realized pair and marginalized over every possibility."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasetwillstate16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    rows = []

    a = read("rescue", store)
    s = read("state", store)
    z = read("named", store)
    order = read("order", store)
    p = read("pair", filament)
    n = len(r)
    valid = a["pair"] < len(p["i"])
    e = a["pair"][valid]
    i = p["i"][e]
    j = a["j"][valid]
    event = s["reply"][:n]
    true = event[:, None] & (s["responder"][:n, None] == np.arange(10))
    y = a["y"][valid]
    actual = a["actual"][valid]
    choice = a["swap"][valid] != np.arange(len(i))
    mask = actual & choice
    for k, _, _ in forecasts(b, src):
        w = order[k + "short"] + order[k + "long"]
        values = {}
        cond = {}
        for tag in ["space", "nav", "now", "old", "wrong", "swap", "fixed", "moved", "sound", "other"]:
            raw = z[k + tag].astype(float)
            prob = raw / np.bincount(e, weights=raw)[e].clip(1)
            cond[tag] = (prob[mask] - y[mask])[:, None] ** 2
            total = np.bincount(i * 10 + j, weights=prob * w[e], minlength=n * 10).reshape(-1, 10)
            loss = (total.sum(1) - event) ** 2
            values[tag] = np.c_[((total - true) ** 2).sum(1) + loss, loss]
        tests = [
            ("nav", "space"),
            ("now", "nav"),
            ("now", "wrong"),
            ("now", "swap"),
            ("now", "fixed"),
            ("now", "old"),
            ("now", "moved"),
            ("sound", "now"),
            ("sound", "other"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], values, tests, ["player", "return"])
        compare(rows, d, r[i[mask]], mask[mask], 0, "conditional", k[:-1], cond, tests, ["candidate"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillwho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
