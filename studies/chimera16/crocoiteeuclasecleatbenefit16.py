"""Compare predicted turn and damage substitutions against a fixed win baseline."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, relay, store, wane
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

    bridge = read("bridge", store)
    risk = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    base = read("matched", wane)
    p = read("pair", relay)
    ix = read("response", store)["ix"]
    active = np.bincount(p["i"][ix], weights=p["step"][ix] | p["fire"][ix], minlength=len(r)) > 0
    for k, _, _ in folds(b, src):
        delta = (
            (law[k + "cue128"] - law[k + "access128"] + risk[k + "historylaw"] - risk[k + "movelaw"])
            * price[k + "slack128"]
        ).sum(1)
        pred = (base[k + "balanced"] + delta).clip(0, 1)
        vals = dict(base=((pred - y) ** 2)[:, None])
        tests = []
        for mode in ["near", "source"]:
            for task in ["turn", "hit"]:
                name = mode + task
                ref = bridge[k + name + "base"]
                for tag in ["real", "wrong"]:
                    z = bridge[k + name + tag]
                    vals[name + tag] = (((pred + z - ref).clip(0, 1) - y) ** 2)[:, None]
                tests.extend([(name + "real", "base"), (name + "real", name + "wrong")])
        for scope, mask in dict(all=r >= 0, active=active, equal=active & (count[:, 0] == count[:, 1])).items():
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatbenefit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
