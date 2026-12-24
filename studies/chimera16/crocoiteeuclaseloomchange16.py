"""Pair late updates only on the same survivor set. Also test compressed win heads."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    q = read("later", store)
    p = read("pair", store)
    z = read("anchor", store)
    v = read("price", store)
    y = read("value", store)["win"]
    for k, _, _ in folds(b, src):
        for lag in [16, 32]:
            t = str(lag)
            idx = q[t + "idx"]
            tasks = ["trade", "damage"]
            err = {
                tag: np.column_stack([(q[t + k + tag + task] - q[t + task]) ** 2 for task in tasks])
                for tag in ["now", "wrong", "start", "turn", "both", "rotate"]
            }
            tests = [("now", "start"), ("now", "wrong"), ("both", "now"), ("turn", "rotate"), ("turn", "start")]
            for scope, mask in dict(all=idx >= 0, multi=q[t + "multi"], quiet=q[t + "quiet"]).items():
                compare(rows, d, p["r"][idx], mask, lag, scope, k[:-1], err, tests, tasks)
        err = {key[len(k) :]: ((prob - y) ** 2)[:, None] for key, prob in v.items() if key.startswith(k)}
        tests = [
            ("aim" + suffix, tag + suffix)
            for suffix in ["", "trade", "damage"]
            for tag in ["gap", "path", "wrong", "arc"]
        ] + [(t, "direct") for t in err if t != "direct"]
        for scope, mask in dict(all=z["i"] >= 0, multi=np.bincount(p["u"]) > 1).items():
            compare(rows, d, r[z["i"]], mask, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomchange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
