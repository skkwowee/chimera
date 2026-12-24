"""Compare the full exchange tree with direct and net-count controls."""

import numpy as np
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
    t = read("task", store)
    z = read("predict", store)
    p = read("impact", store)
    q = read("value", store)
    r = o["r"]
    y = o["win"]
    i, j = t["i"], t["j"]
    for k, _, _ in folds(b, o["src"]):
        for horizon in [32, 64, 128]:
            key = k + str(horizon)
            code = p["code" + str(horizon)]
            prices = p[key + "price"]
            truth = np.eye(4)[code]
            err = {}
            win = dict(
                base=q[k + "space"],
                net=q[k + "sentnow"],
                plug=(q[k + "space"] + q[k + "sentnow"] - q[k + "sentspace"]).clip(0, 1),
            )
            for tag in ["space", "now", "old", "swap", "cue", "other"] if horizon == 64 else ["space", "now"]:
                mass = p[key + tag]
                win[tag] = (mass * prices).sum(1)
                win["adj" + tag] = (win["base"] + ((mass - p[key + "space"]) * prices).sum(1)).clip(0, 1)
                win["direct" + tag] = p[k + tag + "direct"]
                err[tag] = np.c_[
                    ((mass - truth) ** 2).sum(1), (mass[:, 1] - mass[:, 2] - truth[:, 1] + truth[:, 2]) ** 2
                ]
            if horizon == 64:
                prob = z[k + "nowsent"]
                a, both = [
                    1 - np.multiply.reduceat(1 - prob * (j // 5 == side), np.r_[0, np.flatnonzero(np.diff(i)) + 1])
                    for side in range(2)
                ]
                mass = np.c_[(1 - a) * (1 - both), a * (1 - both), both * (1 - a), a * both]
                win["independent"] = (mass * prices).sum(1)
                err["independent"] = np.c_[
                    ((mass - truth) ** 2).sum(1), (mass[:, 1] - mass[:, 2] - truth[:, 1] + truth[:, 2]) ** 2
                ]
            tests = [("now", tag) for tag in err if tag != "now"]
            compare(rows, d, r, o["core"], horizon, "impact", k[:-1], err, tests, ["sides", "margin"])
            loss = {tag: ((v - y) ** 2)[:, None] for tag, v in win.items()}
            tests = [("now", tag) for tag in win if tag != "now" and not tag.startswith("adj")] + [
                ("adjnow", "base"),
                ("directnow", "base"),
            ]
            if horizon == 64:
                tests += [("independent", "base"), ("independent", "directnow")]
            compare(rows, d, r, o["core"], horizon, "value", k[:-1], loss, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbinpayoff.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
