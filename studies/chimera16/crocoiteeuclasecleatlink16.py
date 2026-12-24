"""Transfer evidence in probability or odds space, with amplitude and source controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, store, wane
from crocoiteeuclasequiverscore16 import compare
from scipy.special import expit, logit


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

    raw = read("risk", wane)
    slot = read("slot", store)
    base = read("matched", wane)
    model = read("count", store)
    law = read("law", wane)
    price = read("price", wane)
    for k, _, _ in folds(b, src):
        p = base[k + "balanced"]
        odds = logit(p.clip(0.00001, 0.99999))

        def shifted(a, b, value):
            a = (a * value).sum(1).clip(0.0001, 0.9999)
            b = (b * value).sum(1).clip(0.0001, 0.9999)
            return a - b, logit(a) - logit(b)

        def joint(a, b, c, d, v):
            left, x = shifted(a, b, v)
            right, y = shifted(c, d, v)
            return left + right, x + y

        prev, t = joint(
            law[k + "cue128"], law[k + "access128"], raw[k + "historylaw"], raw[k + "movelaw"], price[k + "slack128"]
        )
        fresh, z = joint(
            model[k + "cue"],
            model[k + "access"],
            slot[k + "roundhistorylaw"],
            slot[k + "roundmovelaw"],
            model[k + "price"],
        )
        rslot = slot[k + "roundmovelaw"]
        team = model[k + "cue"]
        access = model[k + "access"]
        val = model[k + "price"]
        _, w = joint(team, access, slot[k + "roundwoundlaw"], rslot, val)
        _, u = shifted(team, access, val)
        mass = 4 * p * (1 - p)
        candidates = dict(
            prev=p + prev,
            rawOdds=expit(odds + t),
            new=p + fresh,
            atten=p + fresh * mass,
            uncertain=p + fresh * np.sqrt(mass),
            odds=expit(odds + z),
            half=expit(odds + 0.5 * z),
            high=expit(odds + 1.5 * z),
            wound=expit(odds + w),
            reverse=expit(odds - z),
            team=expit(odds + 2 * u),
            player=expit(odds + 2 * (z - u)),
            direct=p,
        )
        err = {tag: ((q.clip(0, 1) - y) ** 2)[:, None] for tag, q in candidates.items()}
        tests = [("odds", tag) for tag in err if tag != "odds"] + [
            (tag, "prev") for tag in ["atten", "uncertain", "half", "rawOdds"]
        ]
        for scope, m in masks(n, count).items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatlink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
