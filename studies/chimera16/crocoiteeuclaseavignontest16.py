"""Separately compare round probabilities and propagation of calibrated death mass."""

import pandas as pd
from crocoiteeuclasearlesfit16 import path
from crocoiteeuclasearleswarp16 import pop
from crocoiteeuclaseavignonjudge16 import judge
from crocoiteeuclaseavignonnet16 import cache, data, folds, read
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    stacked = read("stack", cache)
    y = read("price", path)["y"]
    old = read("value", pop)
    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        base = stacked[k + "windirect"][: len(src)]
        vals["warp"] = old[k + "warp"]
        vals["direct"] = base
        for tag in ["margin", "tactical"]:
            p = stacked[k + "win" + tag][: len(src)]
            vals[tag] = p
            vals["mix" + tag] = (vals["warp"] + 0.5 * (p - base)).clip(0, 1)
        err = {t: ((p - y) ** 2)[:, None] for t, p in vals.items()}
        tests = [
            ("direct", "warp"),
            ("margin", "direct"),
            ("tactical", "direct"),
            ("tactical", "margin"),
            ("mixmargin", "warp"),
            ("mixtactical", "warp"),
        ]
        compare(rows, d, n["r"], y >= 0, 0, "all", k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseavignonround.csv", index=False, float_format="%.10f")
    tests = [(tag, "raw") for tag in ["scale", "clock", "joint"]] + [
        ("mix" + tag, "arles") for tag in ["raw", "scale", "clock", "joint"]
    ]
    judge("stack", "test", tests)


if __name__ == "__main__":
    main()
