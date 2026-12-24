"""Factorial head swaps and exposure controls using only fold-local fits."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, losses, read, store, wane
from crocoiteeuclasequiverscore16 import compare


def masks(n, count):
    age = n["age"]
    return dict(
        all=age > 0,
        first=age == 32,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        early=age <= 320,
        mid=(age > 320) & (age <= 960),
        late=age > 960,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    y = b["win"][src]
    rows = []

    law = read("law", wane)
    price = read("price", wane)
    slot = read("slot", store)
    model = read("count", store)
    risk = read("risk", wane)
    base = read("matched", wane)
    prior = read("select", store)
    obs = losses(f, 128)
    s = read("slot", wane)
    i, v = s["i"], s["v"]
    for k, _, _ in folds(b, src):
        split = k[:-1]
        x = [law[k + "cue128"] - law[k + "access128"], model[k + "cue"] - model[k + "access"]]
        val = [price[k + "slack128"], model[k + "price"]]
        z = {
            name: pool[k + prefix + "historylaw"] - pool[k + prefix + "movelaw"]
            for name, prefix, pool in [("raw", "", risk)] + [(h, h, slot) for h in ["round", "frame", "player"]]
        }
        p = {}
        for c in range(2):
            for t in range(2):
                for tag, delta in z.items():
                    p[str(c) + str(t) + tag] = base[k + "balanced"] + ((x[c] + delta) * val[t]).sum(1)
        correction = p["00raw"] - base[k + "balanced"]
        for name in ["label", "time", "both", "man", "intercept"]:
            p[name] = prior[k + name] + correction
        p["base"] = base[k + "route"] + correction
        p["direct"] = base[k + "balanced"]
        p["wound"] = base[k + "balanced"] + (
            (x[1] + slot[k + "roundwoundlaw"] - slot[k + "roundmovelaw"]) * val[1]
        ).sum(1)
        tests = [(name, "00raw") for name in p if name != "00raw"] + [("11round", "wound"), ("11round", "11raw")]
        err = {tag: ((u.clip(0, 1) - y) ** 2)[:, None] for tag, u in p.items()}
        for scope, mask in masks(n, count).items():
            compare(rows, d, r, mask, 0, scope, split, err, tests, ["win"])
        target = (obs @ np.array([3, 1]))[:, None] == np.arange(9)
        joint = {
            tag: ((prob - target) ** 2).sum(1)[:, None]
            for tag, prob in [
                ("team", law[k + "cue128"]),
                ("weighted", model[k + "cue"]),
                ("raw", risk[k + "historylaw"]),
            ]
            + [(name, slot[k + name + "historylaw"]) for name in ["round", "frame", "player"]]
        }
        dead = {
            name: ((u[i, v] - (s["delay"] <= 128)) ** 2)[:, None]
            for name, u in [("raw", risk[k + "history"])]
            + [(name, slot[k + name + "history"]) for name in ["round", "frame", "player"]]
        }
        tests = [(name, "raw") for name in ["round", "frame", "player"]]
        for scope, mask in masks(n, count).items():
            compare(rows, d, r, mask, 0, scope, split, joint, tests + [("weighted", "team")], ["law"])
            compare(rows, d, r[i], mask[i], 0, scope, split, dead, tests, ["death"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatweights.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
