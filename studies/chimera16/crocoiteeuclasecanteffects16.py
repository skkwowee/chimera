"""Price future shot branches only at the original read. Evaluate delayed replies separately."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    q = read("late", store)
    a = read("land", store)
    g = read("gates", store)
    s = read("pose", flint)
    tags = ["plain", "impact", "view", "wrong", "turn", "path", "team"]
    tests = [("view", tag) for tag in tags if tag != "view"] + [("turn", "impact"), ("path", "impact")]
    for k, _, _ in folds(b, src):
        err = {
            tag: np.c_[
                (q[k + tag + "reply"] - q["returned"]) ** 2,
                (q[k + tag + "dead"] - q["death"]) ** 2,
                (q[k + tag + "win"] - q["win"]) ** 2,
            ]
            for tag in tags
        }
        for scope, mask in dict(all=a["i"] >= 0, quiet=q["cold"], silent=~q["after"], fired=q["after"]).items():
            compare(rows, d, r[a["i"]], mask, 8, scope, k[:-1], err, tests, ["reply", "death", "win"])
        vals = {}
        for tag in ["both", "kin"]:
            for mode in ["mix", "direct"]:
                vals[tag + mode] = np.c_[
                    (g[k + tag + "fire"] - g["fire"]) ** 2,
                    (g[k + tag + "stop"] - g["stop"]) ** 2,
                    (g[k + tag + mode] - g["hit"]) ** 2,
                ]
        for scope, mask in dict(all=s["i"] >= 0, active=g["active"], other=~g["active"]).items():
            compare(
                rows,
                d,
                r[s["i"]],
                mask,
                0,
                scope,
                k[:-1],
                vals,
                [("kinmix", "bothmix"), ("kinmix", "kindirect"), ("kindirect", "bothdirect")],
                ["fire", "slowFire", "damage"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecanteffects.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
