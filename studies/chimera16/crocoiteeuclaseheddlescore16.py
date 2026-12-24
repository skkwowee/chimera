"""Pair model scores on all touches and supported touches."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseheddlefield16 import weft
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("tap", weft)
    p = read("probe", weft)
    f = read("field", store)
    q = read("aim", store)
    ix = f["ix"]
    count = f["off"].sum(1)
    clear = (f["clear"] & (f["ability"][:, :, None] == 1)).any((1, 2))
    for k, _, _ in folds(b, src):
        tags = [key[len(k) : -3] for key in q if key.startswith(k) and key.endswith("win")]
        err = {tag: np.column_stack([(q[k + tag + t] - p[t]) ** 2 for t in ["hold", "win"]]) for tag in tags}
        tests = [("actual", tag) for tag in tags if tag != "actual"] + [
            (tag, "space") for tag in tags if tag not in ("actual", "space")
        ]
        for scope, mask in dict(all=count >= 0, multi=count > 0, blocked=(count > 0) & ~clear, peers=count > 1).items():
            compare(rows, d, o["r"][ix], mask, 0, scope, k[:-1], err, tests, ["hold", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddlescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
