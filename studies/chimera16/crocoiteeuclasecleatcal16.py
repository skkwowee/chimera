"""Calibration at fixed elapsed landmarks. Duration strata are retrospective only."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, store, wane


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

    s = read("slot", wane)
    i, v = s["i"], s["v"]
    raw = read("risk", wane)
    slot = read("slot", store)
    base = read("matched", wane)
    model = read("count", store)
    law = read("law", wane)
    price = read("price", wane)
    length = np.bincount(r)[r]
    for k, _, _ in folds(b, src):
        p0 = base[k + "balanced"]

        def change(team, risk, value):
            return ((team + risk) * value).sum(1)

        prev = change(
            law[k + "cue128"] - law[k + "access128"], raw[k + "historylaw"] - raw[k + "movelaw"], price[k + "slack128"]
        )
        fresh = change(
            model[k + "cue"] - model[k + "access"],
            slot[k + "roundhistorylaw"] - slot[k + "roundmovelaw"],
            model[k + "price"],
        )
        for task, probs, idx, target in [
            (
                "death",
                dict(
                    raw=raw[k + "history"][i, v],
                    frame=slot[k + "framehistory"][i, v],
                    round=slot[k + "roundhistory"][i, v],
                ),
                i,
                s["delay"] <= 128,
            ),
            ("win", dict(raw=(p0 + prev).clip(0, 1), round=(p0 + fresh).clip(0, 1), direct=p0), np.arange(len(r)), y),
        ]:
            ids = r[idx]
            t = n["age"][idx]
            groups = {"pooled": t > 0, "byRound": t > 0}
            for mark in [0, 5, 10, 15, 20, 25, 30, 35]:
                groups["at" + str(mark)] = t == mark * 64 + 32
            for lower, upper in [(0, 5), (5, 15), (15, 25), (25, 35), (35, 99)]:
                groups["length" + str(upper)] = (length[idx] > lower) & (length[idx] <= upper)
            for scope, m in groups.items():
                if not m.any():
                    continue
                w = np.ones(m.sum()) if scope == "pooled" else 1 / np.bincount(ids[m])[ids[m]]
                w /= w.sum()
                for name, prob in probs.items():
                    pred = prob[m]
                    actual = target[m]
                    gap = pred - actual
                    bins = np.minimum(9, (pred * 10).astype(int))
                    rows.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            task=task,
                            name=name,
                            reads=m.sum(),
                            rounds=len(np.unique(ids[m])),
                            mean=w @ pred,
                            observed=w @ actual,
                            brier=w @ gap**2,
                            ece=abs(np.bincount(bins, weights=w * gap)).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
