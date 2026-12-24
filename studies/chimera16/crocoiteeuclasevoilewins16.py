"""Round outcome comparisons for same landmark and team state."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", store)["ix"]
    z = read("team", store)
    rows = []
    tests = [("now", "base")]
    for state in ["base", "now"]:
        for task in ["aim", "hit", "kill"]:
            for role in ["side", "role"]:
                prefix = state + "_" + role + "_" + task + "_"
                tests.extend([(prefix + tag, state) for tag in ["oracle", "now", "nowcue", "nowhelp", "damage"]])
                tests.extend([(prefix + "now", prefix + tag) for tag in ["motion", "old", "swap"]])
            tests.append((state + "_role_" + task + "_now", state + "_side_" + task + "_now"))
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: ((q - z["y"]) ** 2)[:, None] for name, q in z.items() if name.startswith(k)}
        compare(rows, d, o["r"][ix], o["core"][ix], 0, "all", k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilewins.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
