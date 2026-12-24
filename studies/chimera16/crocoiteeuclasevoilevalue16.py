"""Round outcome comparisons for same landmark and team state."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", store)["ix"]
    z = read("cost", store)
    rows = []
    tests = []
    for role in ["side", "scarce", "real", "wrong"]:
        tests.extend([(role + tag, "direct") for tag in ["oracle", "now", "split"]])
        tests.extend([(role + "now", role + tag) for tag in ["old", "motion", "swap"]])
    for tag in ["oracle", "now", "split"]:
        tests.extend([("real" + tag, name + tag) for name in ["side", "scarce", "wrong"]])
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: ((q - z["y"]) ** 2)[:, None] for name, q in z.items() if name.startswith(k)}
        compare(rows, d, o["r"][ix], o["core"][ix], 0, "all", k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
