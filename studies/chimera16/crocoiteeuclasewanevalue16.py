"""Win transfer using aggregate counts or marginal live-slot risk. Never condition on held-out deaths."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasewanelaw16 import OUT, data, folds, read, relay, spur, store


def scopes(count, n):
    return dict(
        all=count[:, 0] > 0,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        lone=count.min(1) == 1,
        late=n["age"] >= 25 * 64,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    risk = read("risk", store)
    law = read("law", store)
    price = read("price", store)
    forecast = read("forecast", store)
    direct = read("direct", spur)
    ctrl = read("control", relay)
    e = read("exchange", relay)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        base = direct[k + "winroute"]
        prior = base + ((e[k + "cue"][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)
        p = dict(base=base, prior=prior, rich=direct[k + "winrich"])
        for h in ["64", "128", "256"]:
            update = law[k + "cue" + h] - law[k + "access" + h]
            for version in ["single", "multi", "terminal", "slack"] if h == "128" else ["multi", "terminal"]:
                value = price[k + version + h]
                p[version + h] = base + (update * value).sum(1)
                if version == "multi":
                    p["mixture" + h] = (law[k + "cue" + h] * value).sum(1)
        v = price[k + "multi128"]
        for tag in ["view", "swap", "lag", "wound", "history", "fake"]:
            p[tag] = base + ((risk[k + tag + "law"] - risk[k + "movelaw"]) * v).sum(1)
        p["average"] = (p["multi128"] + p["history"]) / 2
        p["long"] = (p["multi256"] + p["multi128"]) / 2
        p["combined"] = p["history"] + p["multi128"] - base
        p["reverse"] = 2 * base - p["history"]
        err = {tag: ((prob.clip(0, 1) - y) ** 2)[:, None] for tag, prob in p.items()}
        tests = (
            [
                ("multi128", tag)
                for tag in [
                    "base",
                    "prior",
                    "rich",
                    "single128",
                    "terminal128",
                    "slack128",
                    "multi64",
                    "multi256",
                    "mixture128",
                    "view",
                    "history",
                ]
            ]
            + [("history", tag) for tag in ["base", "prior", "view", "wound", "swap", "lag", "fake", "reverse"]]
            + [
                (tag, "prior")
                for tag in ["average", "long", "combined", "multi256", "mixture128", "mixture256", "view"]
            ]
        )
        reach = {
            tag: np.c_[(forecast[k + tag + "win"] - y) ** 2, (forecast[k + tag + "tap"] - (a["tap"] <= 320)) ** 2]
            for tag in ["still2", "wrong2", "pace2", "toward1", "toward2", "toward4"]
        }
        reach["route"] = np.c_[(base - y) ** 2, (direct[k + "taproute"] - (a["tap"] <= 320)) ** 2]
        for scope, mask in scopes(count, n).items():
            compare(rows, d, r, mask, 0, scope, k[:-1], err, tests, ["win"])
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                k[:-1],
                reach,
                [("toward2", tag) for tag in reach if tag != "toward2"],
                ["direct", "tap"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewanevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
