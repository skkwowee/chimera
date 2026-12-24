"""Cross-landmark transfer, always keeping the target populations distinct."""

import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    pooled = read("pool", store)
    clock = read("control", store)
    a = read("access", store)
    price = read("price", wane)
    raw = read("risk", wane)
    risk = read("risk", cant)
    law = read("law", wane)
    q = read("team", cant)
    base = read("shrink", cleat)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        delta = (
            (q[k + "one"] - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]
        ).sum(1)
        best = (base[k + "3"] + delta).clip(0, 1)
        for scope, r, target, benchmark, part in [
            ("kill", a["r"], y[a["i"]], clock[k + "route8"], slice(len(y), None)),
            ("grid", n["r"], y, best, slice(None, len(y))),
        ]:
            pred = {key[len(k) :]: prob[part] for key, prob in pooled.items() if key.startswith(k)}
            pred["baseline"] = benchmark
            if scope == "kill":
                pred["gap"] = clock[k + "gap8"]
            err = {tag: ((prob - target) ** 2)[:, None] for tag, prob in pred.items()}
            tests = [(t, "baseline") for t in pred if t != "baseline"]
            for pen in ["3", "30"]:
                for w in ["0", "5", "10"]:
                    end = w + "p" + pen
                    tests.extend([("aim" + end, "core" + end), ("aim" + end, "wrong" + end)])
                tests.extend([("aim5p" + pen, "aim10p" + pen), ("aim5p" + pen, "aim0p" + pen)])
            compare(rows, d, r, r >= 0, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelcross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
