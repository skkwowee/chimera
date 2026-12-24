"""Change one casualty distribution at a time, comparing against the penalty-three baseline."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasewanelaw16 import losses


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    base = read("shrink", cleat)
    new = read("risk", store)
    team = read("team", store)
    raw = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    y = b["win"][src]
    target = np.arange(9) == (losses(f, 128) @ np.array([3, 1]))[:, None]
    for k, _, _ in folds(b, src):
        err = {}
        for tag in ["both", "room", "actor", "swap", "motion", "baseline", "player", "count"]:
            z = law[k + "cue128"] if tag in ("baseline", "player") else team[k + ("both" if tag == "count" else tag)]
            q = (
                raw[k + "historylaw"]
                if tag in ("baseline", "count")
                else new[k + ("both" if tag == "player" else tag) + "law"]
            )
            delta = ((z - law[k + "access128"] + q - raw[k + "movelaw"]) * price[k + "slack128"]).sum(1)
            err[tag] = np.c_[((base[k + "3"] + delta).clip(0, 1) - y) ** 2, ((z - target) ** 2).sum(1)]
        tests = [("both", tag) for tag in err if tag != "both"]
        for scope, m in dict(
            all=r >= 0, first=n["age"] == 32, equal=count[:, 0] == count[:, 1], multi=count.min(1) > 1
        ).items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, tests, ["win", "joint"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflinttransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
