"""Direction and timing controls restricted to living teammates of the victim."""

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

    t = read("task", store)
    o = read("data", store)
    p = read("pivot", store)
    ray = read("ray", store)
    i, j, u = t["i"], t["j"], t["u"]
    eligible = o["core"][i] & t["ally"]
    peers = o["count"][i, u // 5] >= 2
    clear = (ray["wall0"] & ~ray["smoke0"])[i, j, u] & (ray["flash0"][i, j] <= 0)
    y = np.c_[t["reply"] <= 96, t["duel"] <= 64, t["advance"] <= 64]
    for k, _, _ in folds(b, o["src"]):
        tags = [key[len(k) : -5] for key in p if key.startswith(k) and key.endswith("reply")]
        err = {
            tag: (np.column_stack([p[k + tag + task] for task in ["reply", "duel", "advance"]]) - y) ** 2
            for tag in tags
        }
        tests = [("clear", tag) for tag in tags if tag != "clear"] + [
            ("now", "gaze"),
            ("now", "position"),
            ("sequence", "stale"),
            ("sequence", "false"),
            ("cue", "swap"),
            ("cue", "past"),
        ]
        for scope, mask in dict(
            all=eligible, multiple=eligible & peers, hidden=eligible & ~clear, visible=eligible & clear
        ).items():
            compare(rows, d, o["r"][i], mask, 32, scope, k[:-1], err, tests, ["reply", "duel", "advance"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbinpair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
