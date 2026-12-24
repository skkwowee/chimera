"""Distinguish gains in duration weighting from reaction signals, including uniform read scoring."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasewanelaw16 import OUT, data, folds, read, relay, store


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
    matched = read("matched", store)
    control = read("weight", store)
    e = read("exchange", relay)
    ctrl = read("control", relay)
    y = b["win"][src]

    for k, _, _ in folds(b, src):
        base = matched[k + "route"]
        prior = ((e[k + "cue"][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)
        v = price[k + "slack128"]
        c = ((law[k + "cue128"] - law[k + "access128"]) * v).sum(1)
        z = ((risk[k + "historylaw"] - risk[k + "movelaw"]) * v).sum(1)
        bal = matched[k + "balanced"]
        p = dict(
            base=base,
            prior=base + prior,
            combined=base + c + z,
            balanced=bal,
            weighted=bal + c + z,
            old=bal + prior,
            double=bal + 2 * z,
        )
        for tag in ["root", "reverse", "floor", "clock", "first"]:
            p[tag] = control[k + tag] + c + z
        vals = {tag: ((prob.clip(0, 1) - y) ** 2)[:, None] for tag, prob in p.items()}
        tests = [("weighted", tag) for tag in p if tag != "weighted"] + [("balanced", "base")]
        mask = scopes(count, n)
        mask.update(first=n["age"] == 32, early=n["age"] <= 320)
        for scope, m in mask.items():
            compare(rows, d, r, m, 0, scope, k[:-1], vals, tests, ["win"])
        # Each read receives equal weight. No series interval for this descriptive score.
        for one, two in tests:
            x, w = vals[one].mean(), vals[two].mean()
            rows.append(
                dict(
                    lag=0,
                    scope="uniform",
                    split=k[:-1],
                    design=one + "_vs_" + two,
                    endpoint="win",
                    n=len(np.unique(r)),
                    series=len(np.unique(d.series.to_numpy()[r])),
                    reads=len(r),
                    one=x,
                    two=w,
                    difference=x - w,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewaneaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
