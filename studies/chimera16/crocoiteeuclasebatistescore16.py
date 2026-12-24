"""Paired, round-weighted, development-only first-response and outcome tests."""

import numpy as np
import pandas as pd
from crocoiteeuclasebatistefit16 import NAMES, OUT, bob, data, designs, folds, read, store
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    z = read("fit", store)
    v = read("value", store)
    i = t["i"]
    rows = []
    for k, _, _ in folds(b, o["src"]):
        vals = {}
        for name in dict(designs(f)):
            err = (z[k + name] - np.eye(5)[z["y"]]) ** 2
            vals[name] = np.c_[err.sum(1), err]
        tests = [
            ("move", "space"),
            ("move", "prior"),
            ("move", "wrong"),
            ("risk", "move"),
            ("now", "risk"),
            ("now", "freeze"),
            ("now", "swap"),
            ("cue", "now"),
            ("cue", "other"),
        ]
        for scope, mask in [("all", t["ally"]), ("multi", t["ally"] & f["available"])]:
            compare(rows, d, o["r"][i], mask & o["core"][i], 32, scope, k[:-1], vals, tests, ["total"] + NAMES)
        tests = [("move", "team"), ("now", "move")]
        for tag in ["team", "move", "now"]:
            tests.extend([(tag + suffix, tag) for suffix in ["oracle", "_space", "_move", "_now", "_cue"]])
            tests.extend([(tag + "_now", tag + "_" + ctrl) for ctrl in ["swap", "freeze", "move"]])
        vals = {name[len(k) :]: ((q - o["win"]) ** 2)[:, None] for name, q in v.items() if name.startswith(k)}
        compare(rows, d, o["r"], o["core"], 32, "all", k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
