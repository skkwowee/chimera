"""Preserve the original team adjustment and replace only the individual survival forecast."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


from crocoiteeuclasecleatcount16 import store as cleat


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    price = read("price", wane)
    raw = read("risk", wane)
    slot = read("slot", wane)
    z = read("risk", store)
    old = read("risk", flint)
    team = read("team", flint)
    law = read("law", wane)
    base = read("shrink", cleat)
    i, j = slot["i"], slot["v"]
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        win = {}
        survival = {}
        for name in ["one", "four", "trend", "brake", "fake", "eight"]:
            a, tag = (old, "both") if name == "eight" else (z, name)
            delta = (
                (team[k + "both"] - law[k + "access128"] + a[k + tag + "law"] - raw[k + "movelaw"])
                * price[k + "slack128"]
            ).sum(1)
            win[name] = ((base[k + "3"] + delta).clip(0, 1) - y)[:, None] ** 2
            survival[name] = ((a[k + tag][i, j] - (slot["delay"] <= 128)) ** 2)[:, None]
        tests = [("one", tag) for tag in win if tag != "one"] + [("brake", "eight"), ("brake", "fake")]
        for scope, m in dict(
            all=r >= 0, first=n["age"] == 32, equal=count[:, 0] == count[:, 1], multi=count.min(1) > 1
        ).items():
            compare(rows, d, r, m, 0, scope, k[:-1], win, tests, ["win"])
            compare(rows, d, r[i], m[i], 0, scope, k[:-1], survival, tests, ["death"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecanttotal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
