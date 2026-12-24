"""Round outcome comparisons for same landmark and team state."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasesergefit16 import data, folds, read, spool, store, voile
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    z = read("fit", store)
    rows = []
    tests = [("context", "direct")]
    for name in ["access", "equipped", "move", "clock", "cover", "all"]:
        tag = "true" + name
        tests.extend(
            [
                (tag + "split", other)
                for other in [
                    "direct",
                    "context",
                    "scarcesplit",
                    "realsplit",
                    "other" + name + "split",
                    tag + "swap",
                    tag + "old",
                ]
            ]
        )
        tests.extend([(tag + "oracle", other) for other in ["realoracle", "other" + name + "oracle"]])
    tests.append(("truemovesplit", "trueaccesssplit"))
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: ((q - z["y"]) ** 2)[:, None] for name, q in z.items() if name.startswith(k)}
        for scope, m in [("all", ix >= 0), ("multiple", o["live"][ix].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, o["r"][ix], o["core"][ix] & m, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
