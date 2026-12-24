"""Report direction-specific performance and controls, conditioning on current wall only."""

import pandas as pd
from crocoiteeuclasebatistefit16 import OUT, bob, data, folds, read, store
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    z = read("edge", store)
    g = read("ray", store)
    m = t["ally"]
    i = t["i"][m]
    rows = []
    bins = read("bins", store)
    both = f["available"][m] & (o["count"][i, t["u"][m] // 5] > 1)
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: (p - z["y"]) ** 2 for name, p in z.items() if name.startswith(k)}
        vals.update({"bin" + name[len(k) :]: (p - z["y"]) ** 2 for name, p in bins.items() if name.startswith(k)})
        tests = [
            ("binboth", tag)
            for tag in [
                "binconstant",
                "binback",
                "binold",
                "binwrong",
                "binpersonal",
                "binshooter",
                "velocity",
                "shape",
                "both",
                "plain",
            ]
        ]
        for scope, mask in [("blocked", ~g["now"][:, 0]), ("both_multiple", ~g["now"][:, 0] & both)]:
            compare(rows, d, o["r"][i], mask & o["core"][i], 32, scope, k[:-1], vals, tests, z["names"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistetime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
