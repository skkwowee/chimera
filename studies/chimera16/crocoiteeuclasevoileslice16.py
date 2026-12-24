"""Round outcome comparisons for same landmark and team state."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", store)["ix"]
    z = read("parts", store)
    rows = []
    tests = []
    for tag in ["now", "split"]:
        for name in ["route", "hp", "gear", "kit"]:
            tests.extend([("real" + name + tag, other + tag) for other in ["wrong" + name, "scarce", "side"]])
        tests.extend([("real" + tag, "wrong" + tag), ("real" + tag, "scarce" + tag)])
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: ((q - z["y"]) ** 2)[:, None] for name, q in z.items() if name.startswith(k)}
        for scope, m in [("all", ix >= 0), ("multiple", o["live"][ix].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, o["r"][ix], o["core"][ix] & m, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoileslice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
