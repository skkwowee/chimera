"""Which slot forecasts improve terminal win values?"""

import pandas as pd
from crocoiteeuclasepoplinfit16 import data, folds, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, *_ = data()
    z = read("value", store)
    tests = []
    for name in ["damage", "death"]:
        for mode in ["side", "resource"]:
            p = name + mode
            tests.extend([(p + tag, "direct") for tag in ["oracle", "now", "linedrift"]])
            tests.extend([(p + "linedrift", p + "now"), (p + "linedriftblend", "warp")])
        tests.append((name + "resourcelinedrift", name + "sidelinedrift"))
    rows = []
    for k, _, _ in folds(b, src):
        vals = {name[len(k) :]: ((p - z["y"]) ** 2)[:, None] for name, p in z.items() if name.startswith(k)}
        compare(rows, d, n["r"], n["r"] >= 0, 0, "all", k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplinjudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
