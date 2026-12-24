"""Fixed forecasts, series intervals and repeated thinning."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, folds, read, serge, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT, spool
from crocoiteeuclasevoilefuture16 import store as voile


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    r = o["r"][ix]
    core = o["core"][ix]
    z = read("sample", store)
    a = read("base", store)
    local = read("pen", serge)
    rows = []
    for k, _, _ in folds(b, o["src"][ix]):
        forecasts = {"local": local[k + "1"], "full": a[k + "matchedhalf"], "direct": a[k + "direct"]}
        for name in ["first", "last", "same", "core"] + [t + str(j) for t in ["thin", "one"] for j in range(5)]:
            forecasts[name] = 0.5 * (z[k + name + "direct"] + z[k + name + "joint"])
            forecasts[name + "D"] = z[k + name + "direct"]
        vals = {name: ((q - a["y"]) ** 2)[:, None] for name, q in forecasts.items()}
        for tag in ["one", "thin"]:
            for suffix in ["", "D"]:
                vals[tag + suffix] = np.mean([vals[tag + str(j) + suffix] for j in range(5)], 0)
        tests = (
            [("full", tag) for tag in ["local", "same", "core", "first", "last", "thin", "one", "direct"]]
            + [("direct", tag) for tag in ["local", "sameD", "coreD", "thinD", "oneD"]]
            + [("same", "thin"), ("thinD", "local"), ("one", "thin")]
        )
        compare(rows, d, r, core, 0, "all", k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
