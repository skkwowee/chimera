"""Compare pressure on the bomb and supporting CT focus under matched controls."""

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
    g = read("race", store)
    ix = p["actual"]
    ct = (o["x"][ix, 32, 5:, 0] > 0).sum(1)
    for k, _, _ in folds(b, src):
        tags = ["control", "aim", "rotate", "defuser", "lag", "access", "focus", "urgent"]
        err = {
            tag: np.column_stack(
                [(g[k + tag + t] - p["win" if t == "mix" else t]) ** 2 for t in ["hold", "win", "mix"]]
            )
            for tag in tags
        }
        tests = [("aim", tag) for tag in tags if tag != "aim"] + [("focus", "control"), ("access", "control")]
        for scope, mask in dict(all=ct > 0, other=ct > 1).items():
            compare(rows, d, o["r"][ix], mask, 0, scope, k[:-1], err, tests, ["hold", "win", "mix"])
            compare(
                rows,
                d,
                o["r"][ix],
                mask,
                0,
                scope,
                k[:-1],
                dict(mix=err["aim"][:, 2:3], direct=err["aim"][:, 1:2]),
                [("mix", "direct")],
                ["victory"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewefttests.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
