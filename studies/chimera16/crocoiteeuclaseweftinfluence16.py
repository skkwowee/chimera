"""Series deletion with frozen predictions and disjoint contributions by bomb age."""

import numpy as np
import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def forecasts(b, src):
    sweep = read("constrain", warp)
    price = read("price", wane)
    raw = read("risk", wane)
    risk = read("risk", cant)
    law = read("law", wane)
    q = read("team", cant)
    base = read("shrink", cleat)
    for k, _, _ in folds(b, src):
        delta = (
            (q[k + "one"] - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]
        ).sum(1)
        old = (base[k + "3"] + delta).clip(0, 1)
        new = ((sweep[k + "rich1"] + old + delta) / 2).clip(0, 1)
        yield k, old, new


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    y = b["win"][src]
    r = n["r"]
    ids, rev, num = np.unique(r, return_inverse=True, return_counts=True)
    series, group, size = np.unique(d.series.to_numpy()[ids], return_inverse=True, return_counts=True)
    age = (n["age"] // 640).clip(max=4)
    for k, old, new in forecasts(b, src):
        gain = (old - y) ** 2 - (new - y) ** 2
        summed = np.bincount(group, weights=np.bincount(rev, weights=gain) / num)
        leave = (summed.sum() - summed) / (len(ids) - size)
        order = np.argsort(-summed)
        for drop in [0, 1, 3, 5, 10]:
            keep = order[drop:]
            rows.append(
                dict(
                    split=k[:-1],
                    scope="deletion",
                    index=drop,
                    series=len(keep),
                    rounds=size[keep].sum(),
                    positive=(summed[keep] > 0).sum(),
                    gain=summed[keep].sum() / size[keep].sum(),
                    min_single=leave.min(),
                    max_single=leave.max(),
                )
            )
        for j in range(5):
            mask = age == j
            ii, rr, nn = np.unique(r[mask], return_inverse=True, return_counts=True)
            rows.append(
                dict(
                    split=k[:-1],
                    scope="age",
                    index=10 * j,
                    rounds=len(ii),
                    gain=np.mean(np.bincount(rr, weights=gain[mask]) / nn),
                    share=(gain[mask] / num[rev[mask]]).sum() / summed.sum(),
                )
            )
        for name, p in [("cant", old), ("warp", new)]:
            w = 1 / num[rev]
            bins = (10 * p).astype(int).clip(max=9)
            for j in range(-1, 10):
                m = bins == j if j >= 0 else bins >= 0
                rows.append(
                    dict(
                        split=k[:-1],
                        scope=name,
                        index=j,
                        rounds=len(np.unique(r[m])),
                        mass=w[m].sum() / w.sum(),
                        predicted=np.average(p[m], weights=w[m]),
                        observed=np.average(y[m], weights=w[m]),
                        brier=np.average((p[m] - y[m]) ** 2, weights=w[m]),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftinfluence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
