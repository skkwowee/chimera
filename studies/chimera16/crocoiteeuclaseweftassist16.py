"""Sensitivity to the cover definition with only one score per actual attempt."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("tap", store)
    p = read("probe", store)
    g = read("guard", store)
    ix = p["actual"]
    ct = (o["x"][ix, 32, 5:, 0] > 0).sum(1)
    for k, _, _ in folds(b, src):
        for pen in [5, 20, 60]:
            tags = ["base", "slack", "line", "aim", "rotate", "other", "defuser", "lag"]
            err = {
                tag: np.column_stack([(g[k + tag + t + str(pen)] - p[t]) ** 2 for t in ["hold", "win"]]) for tag in tags
            }
            tests = [("aim", tag) for tag in tags if tag != "aim"] + [("line", "slack")]
            for scope, mask in dict(all=ct > 0, multiple=ct > 1, three=ct > 2).items():
                if mask.sum() < 10:
                    continue
                compare(rows, d, o["r"][ix], mask, 0, scope + str(pen), k[:-1], err, tests, ["hold", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftassist.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
