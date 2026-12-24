"""Compare expected tactical value to a locally refit direct forecast and fixed grid transfer."""

import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, spool, store
from crocoiteeuclasebraidfit16 import data, folds
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o = read("data", spool)

    p = read("price", store)
    grid = read("apply", spool)
    rows = []
    for k, _, _ in folds(b, o["src"]):
        values = {key[len(k) :]: (p[key] - o["win"])[:, None] ** 2 for key in p if key.startswith(k)}
        values["grid"] = (grid[k + "nowdirect"] - o["win"])[:, None] ** 2
        tests = [(name, "grid") for name in values if name != "grid"]
        for base in ["now", "base"]:
            tests.extend(
                [(name, base + "direct") for name in values if name.startswith(base) and name != base + "direct"]
            )
            tests.extend([(base + "cover" + name, base + "pair" + name) for name in ["reply", "safe", "lost"]])
        for lag in [-1, 0, 16, 32]:
            keep = o["core"] & ((o["lag"] <= 32) if lag == -1 else (o["lag"] == lag))
            compare(rows, d, o["r"], keep, lag, "round", k[:-1], values, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
