"""Simultaneous team and individual substitutions."""

import numpy as np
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
    z = read("risk", store)
    old = read("risk", flint)
    previous = read("team", flint)
    team = read("team", store)
    from crocoiteeuclaseflintteam16 import losses

    target = np.arange(9) == (losses(f, 128) @ np.array([3, 1]))[:, None]
    law = read("law", wane)
    base = read("shrink", cleat)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        win = {}
        survival = {}
        for name in ["one", "four", "trend", "recent", "fake", "eight"]:
            a, tag = (old, "both") if name == "eight" else (z, "one" if name in ("recent", "fake") else name)
            pred = previous[k + "both"] if name == "eight" else team[k + name]
            delta = (
                (pred - law[k + "access128"] + a[k + tag + "law"] - raw[k + "movelaw"]) * price[k + "slack128"]
            ).sum(1)
            win[name] = ((base[k + "3"] + delta).clip(0, 1) - y)[:, None] ** 2
            survival[name] = ((pred - target) ** 2).sum(1)[:, None]
        tests = [("one", tag) for tag in win if tag != "one"] + [("recent", "fake")]
        for scope, m in dict(
            all=r >= 0, first=n["age"] == 32, equal=count[:, 0] == count[:, 1], multi=count.min(1) > 1
        ).items():
            compare(rows, d, r, m, 0, scope, k[:-1], win, tests, ["win"])
            compare(rows, d, r, m, 0, scope, k[:-1], survival, tests, ["joint"])
    q = read("model", store)
    prior = read("model", flint)
    s = read("pose", flint)
    i, j, h = s["i"], s["j"], s["h"]
    e = read("events", flint)
    from crocoiteeuclasecantprobe16 import speeds

    velocity = speeds(read("history", store)["x"])

    def mag(tag, v):
        return np.linalg.norm(velocity[tag][i, v], axis=1)

    active = mag("four", j) > 100
    braking = (mag("four", j) < 45) & (mag("past", j) > 100)
    groups = dict(
        all=i >= 0,
        active=active,
        braking=braking,
        enemy=mag("four", h) > 100,
        quiet=(mag("four", j) < 45) & (mag("four", h) < 45),
        equal=count[i, 0] == count[i, 1],
    )
    tasks = dict(open=e["exposure"] <= 64, early=e["exposure"] <= 16, hit=e["hit"] <= 128)
    for k, _, _ in folds(b, src):
        err = {
            name: np.column_stack([(q[k + name + task] - y) ** 2 for task, y in tasks.items()])
            for name in ["one", "two", "four", "old", "trend", "swap", "reverse", "multi", "brake", "fake"]
        }
        err["eight"] = np.column_stack([(prior[k + "both" + task] - y) ** 2 for task, y in tasks.items()])
        tests = [("one", "eight"), ("one", "trend"), ("one", "two")]
        for scope, mask in groups.items():
            compare(rows, d, r[i], mask, 0, scope, k[:-1], err, tests, list(tasks))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantjoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
