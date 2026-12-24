"""Immediate any-death horizon checks, including multiple opponents."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", filament)
    rows = []

    from crocoiteeuclasehankdistill16 import weave

    p = read("range", store)
    m = read("mass", store)
    h = read("data", weave)
    live = h["x"][: len(r), -1, :, 0] > 0
    multi = (live.reshape(-1, 2, 5).sum(2) > 1).all(1)
    for k, _, _ in forecasts(b, src):
        vals = {
            tag: np.column_stack([(p[k + tag + str(t)] - (f["dt"] < t)) ** 2 for t in [32, 64, 128]])
            for tag in ["near", "alt", "swap", "still", "clear", "range", "joint", "mutual"]
        }
        tests = [("near", tag) for tag in vals if tag != "near"] + [("joint", "range")]
        for scope, mask in [("all", r >= 0), ("both", multi)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["half", "one", "two"])
            err = {
                "base": (m[k + "nowfast"] - m["early"])[:, None] ** 2,
                **{name: vals[name][:, [1]] for name in ["near", "range", "joint"]},
            }
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                k[:-1],
                err,
                [(name, "base") for name in ["near", "range", "joint"]],
                ["one"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankgap.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
