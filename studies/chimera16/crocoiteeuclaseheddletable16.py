"""Compare map-only bearings with spectator bearings on the same held-out attempts."""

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
    f = read("field", store)
    p = read("probe", weft)
    q = read("lane", store)
    ix = f["ix"]
    many = f["off"].any(1)
    clear = (f["clear"] & (f["ability"][:, :, None] == 1)).any((1, 2))
    for k, _, _ in folds(b, src):
        for prefix in ["roster", "full"]:
            tags = [
                "",
                "space",
                "current",
                "left",
                "right",
                "old",
                "held",
                "outward",
                "true",
                "hidden",
                "both",
                "previous",
            ]
            err = {
                tag or "base": np.column_stack([(q[k + prefix + tag + t] - p[t]) ** 2 for t in ["hold", "win"]])
                for tag in tags
            }
            tests = [("current", tag) for tag in err if tag != "current"] + [
                ("true", "space"),
                ("hidden", "space"),
                ("both", "true"),
                ("space", "base"),
                ("both", "previous"),
            ]
            for scope, mask in dict(all=ix >= 0, multi=many, blocked=many & ~clear).items():
                compare(rows, d, o["r"][ix], mask, 0, prefix + scope, k[:-1], err, tests, ["hold", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddletable.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
