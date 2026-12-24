"""Score direct casualty probabilities and possible loss of all currently feasible defusers."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("risk", store)
    a = read("access", store)
    clock = read("clock", store)
    value = read("price", store)
    nxt = read("next", store)
    live = a["live"]
    row, v = q["row"], q["v"]
    first = q["target"]
    margin = clock["margin"]
    viable = margin >= 0
    last = viable & (viable.sum(1) == 1)[:, None]
    y = clock["y"]
    truth = np.c_[first, ~first.any(1)]
    for k, _, _ in folds(b, src):
        err = {}
        single = {}
        for tag in ["base", "view", "wrong", "lag", "cue", "fake"]:
            prob = np.zeros_like(live, float)
            prob[row, v] = q[k + tag + "risk"]
            mass = prob.sum(1)
            scaled = prob / mass.clip(1)[:, None]
            law = np.c_[scaled, 1 - mass.clip(0, 1)]
            pred = (law * value[k + "routefull"]).sum(1)
            err[tag] = np.c_[((law - truth) ** 2).sum(1), (pred - y) ** 2, (((law[:, :10] - first) * last).sum(1)) ** 2]
            single[tag] = np.c_[
                (prob[row, v] - first[row, v]) ** 2, (q[k + tag + "dead"] - (~nxt["alive"][row, v])) ** 2
            ]
        tests = [("view", tag) for tag in err if tag != "view"] + [("cue", "fake")]
        for scope, mask in dict(
            all=y >= 0, only=last.any(1), backup=viable.sum(1) > 1, late=a["age"] >= 26 * 64
        ).items():
            mask = mask & ~q["multiple"]
            compare(rows, d, a["r"], mask, 0, scope, k[:-1], err, tests, ["joint", "win", "critical"])
            compare(rows, d, a["r"][row], mask[row], 0, scope, k[:-1], single, tests, ["first", "death"])
        out = {name: v[:, 1:2] for name, v in err.items()}
        out["direct"] = ((clock[k + "route8"] - y) ** 2)[:, None]
        compare(rows, d, a["r"], ~q["multiple"], 0, "all", k[:-1], out, [("view", "direct")], ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelvulnerable.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
