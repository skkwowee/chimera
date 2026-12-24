"""Carry motion-based slot risk through casualty branches, keeping Wane's prices fixed."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


from crocoiteeuclasecleatcount16 import store as cleat


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    base = read("shrink", cleat)
    new = read("risk", store)
    raw = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    slot = read("slot", wane)
    i, v = slot["i"], slot["v"]
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        names = ["both", "motion", "actor", "enemy", "back", "lag", "room", "swap", "history"]
        team = law[k + "cue128"] - law[k + "access128"]
        death = {}
        win = {}
        for name in names:
            prob = raw if name == "history" else new
            death[name] = ((prob[k + name][i, v] - (slot["delay"] <= 128)) ** 2)[:, None]
            adj = prob[k + name + "law"] - raw[k + "movelaw"]
            pred = base[k + "3"] + ((team + adj) * price[k + "slack128"]).sum(1)
            win[name] = ((pred.clip(0, 1) - y) ** 2)[:, None]
        tests = [("both", tag) for tag in names if tag != "both"]
        for scope, m in dict(
            all=r >= 0,
            first=n["age"] == 32,
            equal=count[:, 0] == count[:, 1],
            multi=count.min(1) > 1,
            early=n["age"] <= 320,
        ).items():
            compare(rows, d, r, m, 0, scope, k[:-1], win, tests, ["win"])
            compare(rows, d, r[i], m[i], 0, scope, k[:-1], death, tests, ["death"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
