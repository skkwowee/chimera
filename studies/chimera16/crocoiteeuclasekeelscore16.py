"""Independent next-death risks versus an explicit involvement and winner decomposition."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasekeelaccess16 import loom
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    p = read("pair", loom)
    z = read("duel", store)
    q = read("next", store)
    s = read("clock", store)
    involved = q["win"] | q["lose"]
    y = np.c_[q["win"], q["lose"]].astype(float)
    u = p["u"]
    critical = (s["margin"][u, p["g"]] >= 0) & ((s["margin"][u] >= 0).sum(1) == 1)
    for k, _, _ in folds(b, src):
        opts = {}
        odds = {}
        for tag in ["gap", "path", "aim", "wrong", "stale", "edge", "fake", "clock", "cue", "arc"]:
            key = k + tag
            any_pair = z[key + "in"]
            chance = z[key + "given"]
            opts[tag] = np.c_[z[key + "win"], z[key + "lose"]]
            opts[tag + "chain"] = np.c_[any_pair * chance, any_pair * (1 - chance)]
            if tag in ["aim", "edge"]:
                opts[tag + "mix"] = np.c_[z[key + "mixwin"], z[key + "mixlose"]]
            odds[tag] = ((chance - q["win"]) ** 2)[:, None]
            odds[tag + "ratio"] = ((opts[tag][:, 0] / opts[tag].sum(1) - q["win"]) ** 2)[:, None]
        err = {}
        for tag, prob in opts.items():
            err[tag] = np.c_[(prob - y) ** 2, (prob.sum(1) - involved) ** 2, ((prob - y) @ np.array([1, -1])) ** 2]
        tests = [("aimchain", t) for t in opts if t != "aimchain"] + [
            ("aim", "path"),
            ("edge", "aim"),
            ("edgechain", "fakechain"),
            ("edgechain", "edge"),
            ("aimmix", "aim"),
        ]
        for scope, mask in dict(
            all=u >= 0,
            multi=p["g"] != p["wrong"],
            clear=p["clear"],
            blocked=~p["clear"],
            ct=p["g"] >= 5,
            critical=critical,
        ).items():
            if len(np.unique(p["r"][mask])) < 12:
                continue
            compare(rows, d, p["r"], mask, 0, scope, k[:-1], err, tests, ["trade", "repeat", "involvement", "net"])
        compare(
            rows,
            d,
            p["r"],
            involved,
            0,
            "involved",
            k[:-1],
            odds,
            [("aim", tag) for tag in odds if tag != "aim"],
            ["winner"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
