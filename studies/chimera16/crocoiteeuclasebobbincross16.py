"""Cross the source of the one-second exchange forecast and conditional victory values."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    g = read("bridge", store)
    l = read("impact", store)
    v = read("value", store)
    r = o["r"]
    y = o["win"]
    for k, _, _ in folds(b, o["src"]):
        grid = g[k + "now"]
        local = l[k + "64now"]
        truth = np.eye(4)[l["code64"]]
        err = {
            key: ((p - truth) ** 2).sum(1, keepdims=True)
            for key, p in dict(local=local, grid=grid, blend=(local + grid) / 2).items()
        }
        compare(rows, d, r, o["core"], 64, "grid", k[:-1], err, [("grid", "local"), ("blend", "local")], ["sides"])
        estimates = dict(
            route=g[k + "basedirect"], direct=g[k + "nowdirect"], space=v[k + "space"], matched=l[k + "nowdirect"]
        )
        for source, mass in [("local", local), ("grid", grid), ("mix", (grid + local) / 2)]:
            for name, p in [("local", l[k + "64price"]), ("grid", g[k + "price"])]:
                estimates[source + name] = (mass * p).sum(1)
        estimates["blend"] = (estimates["locallocal"] + estimates["gridgrid"]) / 2
        loss = {tag: ((p - y) ** 2)[:, None] for tag, p in estimates.items()}
        tests = [("gridgrid", tag) for tag in estimates if tag != "gridgrid"] + [
            ("blend", "locallocal"),
            ("blend", "direct"),
            ("gridlocal", "locallocal"),
            ("localgrid", "locallocal"),
            ("direct", "route"),
            ("direct", "matched"),
            ("direct", "space"),
        ]
        compare(rows, d, r, o["core"], 64, "grid", k[:-1], loss, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbincross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
