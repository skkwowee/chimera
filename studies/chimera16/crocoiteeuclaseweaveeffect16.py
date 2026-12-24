"""Do replies improve forecasts, and do they change victory forecasts out of fold?"""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    law = read("law", store)
    h = read("data", store)
    z = read("features", store)
    p = read("price", store)
    q = read("race", store)
    r = n["r"]
    i = np.arange(len(r))
    eligible = np.zeros(len(h["r"]), bool)
    eligible[h["i"][z["yes"] & z["allow"]]] = True
    y = b["win"][src]
    tags = ["base", "pair", "help", "before", "fake", "sound", "other"]
    controls = ["plain", "role", "timing", "wrong", "old", "reports"]
    tests = [("help", tag) for tag in tags if tag != "help"] + [("sound", "other")]
    for k, _, warp in forecasts(b, src):
        for clock in ["rolling", "fixed"]:
            label = law[clock]
            reply = (label > 0) & (label % 2 == 0)
            err = {}
            conditional = {}
            win = {}
            for tag in tags + controls:
                mass = law[k + clock + tag]
                ret = mass[:, 2::2].sum(1)
                brier = ((mass - np.eye(17)[label]) ** 2).sum(1)
                value = (mass * p[k + "full" + clock]).sum(1)
                win[tag] = value
                err[tag] = np.c_[brier, (ret - reply) ** 2, (value - y) ** 2]
                if tag in tags:
                    prob = law[k + clock + tag + "conditional"][i, (h["dt"][i] > 64).astype(int)]
                    conditional[tag] = ((prob - reply) ** 2)[:, None]
            compare(rows, d, r, eligible[i], 0, clock + "given", k[:-1], conditional, tests, ["reply"])
            compare(
                rows,
                d,
                r,
                i >= 0,
                0,
                clock,
                k[:-1],
                err,
                tests + [("help", t) for t in controls],
                ["joint", "reply", "win"],
            )
            if clock == "rolling":
                for name in ["first", "trade"]:
                    win[name] = (law[k + clock + "help"] * p[k + name + clock]).sum(1)
            win.update(warp=warp, direct=q[k + "nowwin"], route=q[k + "basewin"])
            for base in ["plain", "pair", "role", "timing"]:
                win["adjust" + base] = (warp + 0.5 * (win["help"] - win[base])).clip(0, 1)
            loss = {tag: ((v - y) ** 2)[:, None] for tag, v in win.items()}
            pairs = [("help", tag) for tag in ["warp", "direct", "route"]] + [
                (tag, "warp") for tag in win if tag.startswith("adjust")
            ]
            if clock == "rolling":
                pairs += [("help", "first"), ("help", "trade"), ("trade", "first")]
            compare(rows, d, r, i >= 0, 0, clock + "value", k[:-1], loss, pairs, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweaveeffect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
