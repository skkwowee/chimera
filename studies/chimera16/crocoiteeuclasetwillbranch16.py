"""Diagnostic round values on realized branches. These outcomes are never available prospectively."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasetwillstate16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]

    rows = []

    p = read("price", store)
    s = read("state", store)
    yes = p["code"] > 0
    idx = np.arange(len(r))
    branch = p["code"]
    reply = s["reply"][: len(r)]
    mask = branch > 0
    # For a fixed death side and clock, flip only the response indicator.
    no = branch - reply.astype(int)
    alt = no + mask.astype(int)
    sign = np.where(s["state"][: len(r)] == 1, -1.0, 1.0)
    quality = []
    for k, _, _ in forecasts(b, src):
        for base in ["base", "now"]:
            vals = {}
            for name in ["plain", "timed", "trade", "full", "saturated"]:
                value = p[k + base + name]
                risk = value[idx, branch]
                vals[name] = (risk - y)[:, None] ** 2
            for scope, keep in [
                ("all", yes),
                ("short", yes & s["early"][: len(r)]),
                ("long", yes & ~s["early"][: len(r)]),
            ]:
                compare(
                    rows,
                    d,
                    r,
                    keep,
                    0,
                    scope,
                    k[:-1] + base,
                    vals,
                    [("full", "plain"), ("full", "timed"), ("trade", "plain"), ("saturated", "full")],
                    ["observed"],
                )
            if base == "base":
                val = p[k + base + "full"]
                delta = sign * (val[idx, alt] - val[idx, no])
                for tag, keep in [("T", sign < 0), ("CT", sign > 0)]:
                    for status in [False, True]:
                        use = keep & mask & (reply == status)
                        w = 1 / np.bincount(r[use])[r[use]]
                        w /= w.sum()
                        quality.append(
                            dict(
                                split=k[:-1],
                                scoring=tag,
                                returned=status,
                                rounds=len(np.unique(r[use])),
                                reads=sum(use),
                                reply_value=w @ delta[use],
                                observed=w @ np.where(sign[use] > 0, y[use], 1 - y[use]),
                                expected=w @ (0.5 + sign[use] * (val[idx, branch][use] - 0.5)),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillbranch.csv", index=False, float_format="%.10f")
    pd.DataFrame(quality).to_csv(OUT / "crocoiteeuclasetwillworth.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
