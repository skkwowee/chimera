"""Hold post-kill cohort and all non-aim state fixed. Separate updates without HP loss."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    q = read("apply", store)
    p = read("freeze", store)
    f = read("field", store)
    ray = read("ray", store)
    i, j = f["i"], f["j"]
    r = o["r"]
    quiet = (o["x"][:, 2, :, 0] == o["x"][:, -1, :, 0]).all(1)
    u = o["u"][i]
    open_now = (ray["wall"] & ~ray["smoke"])[i, j, u] & (ray["flash"][i, j] <= 0)
    tags = ["now", "old", "fixed", "pre", "swap", "side"]
    tests = [("now", tag) for tag in tags[1:]]
    for k, _, _ in folds(b, o["src"]):
        team = {tag: (np.c_[q[k + tag + "direct"], q[k + tag + "chain"]] - o["win"][:, None]) ** 2 for tag in tags}
        individual = {
            tag: (np.c_[p[k + tag + "reply"], p[k + tag + "hit"]] - np.c_[f["reply"], f["delay"] <= 32]) ** 2
            for tag in tags
        }
        for lag in [0, 8, 16, 24, 32, 48, 64]:
            at = o["core"] & (o["lag"] == lag)
            for scope, mask in dict(all=at, quiet=at & quiet).items():
                compare(rows, d, r, mask, lag, scope, k[:-1], team, tests, ["win", "chain"])
                compare(rows, d, r[i], mask[i], lag, scope, k[:-1], individual, tests, ["reply", "hit"])
            if lag in [16, 32]:
                for scope, mask in dict(open=open_now, blocked=~open_now).items():
                    compare(rows, d, r[i], at[i] & mask, lag, scope, k[:-1], individual, tests, ["reply", "hit"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespoolisolate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
