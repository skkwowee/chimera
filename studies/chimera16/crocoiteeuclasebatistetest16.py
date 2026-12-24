"""Report direction-specific performance and controls, conditioning on current wall only."""

import pandas as pd
from crocoiteeuclasebatistefit16 import OUT, bob, data, folds, read, store
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    z = read("line", store)
    g = read("ray", store)
    m = t["ally"]
    i = t["i"][m]
    rows = []
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: (p - z["y"]) ** 2 for name, p in z.items() if name.startswith(k)}
        tests = [("velocity", "now"), ("personal", "velocity"), ("shooter", "velocity"), ("union", "both")] + [
            ("both", tag) for tag in ["velocity", "old", "wrong", "back", "personal", "shooter"]
        ]
        for scope, mask in [
            ("all", i >= 0),
            ("multiple", f["available"][m]),
            ("open", g["now"][:, 0]),
            ("blocked", ~g["now"][:, 0]),
        ]:
            compare(rows, d, o["r"][i], mask & o["core"][i], 32, scope, k[:-1], vals, tests, z["names"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
