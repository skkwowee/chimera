"""Transfer action predictions via training-only branch coefficients at the death landmark."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    q = read("value", store)
    r = o["r"]
    for k, _, _ in folds(b, o["src"]):
        space = q[k + "space"]
        err = {
            tag: ((q[k + tag] - o["win"]) ** 2)[:, None]
            for tag in ["route", "space", "motion", "prior", "wrong", "now", "old", "swap"]
        }
        tests = [("space", "route"), ("motion", "space"), ("now", "space"), ("now", "old"), ("now", "swap")]
        for name in ["advance", "reply", "death", "sent", "together"]:
            baseline = q[k + name + "space"]
            err[name] = ((q[k + name + "now"] - o["win"]) ** 2)[:, None]
            for tag in ["motion", "prior", "wrong", "risk", "now", "old", "swap", "cue", "other", "history"]:
                pred = (space + q[k + name + tag] - baseline).clip(0, 1)
                err[name + tag] = ((pred - o["win"]) ** 2)[:, None]
            tests += [
                (name, "space"),
                (name + "now", "space"),
                (name + "now", "now"),
                (name + "now", name + "old"),
                (name + "now", name + "swap"),
                (name + "cue", name + "now"),
            ]
        compare(rows, d, r, o["core"], 32, "all", k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbintransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
