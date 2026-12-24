"""Projected-opening calls at scheduled times. Include complete failures and partial direction hits."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, data, folds, read, weave
from crocoiteeuclasetartanjoint16 import models
from crocoiteeuclasetartanlink16 import bank, pairs, store


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    bundle = bank()
    wide = read("wide", store)
    control = read("control", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i]
    t = a["tick"][i]
    dt = a["dt"][i]
    eligible = (i < len(src)) & (f["live"].reshape(-1, 2, 5).sum(2).min(1)[i.clip(max=len(src) - 1)] > 1)
    opening = np.isin(np.arange(len(i)), bundle[0]["ix"])
    actual = yes & (dt > 32)
    rows = []
    for k, _, _ in folds(b, src):
        for tag, q in models(a, k, bundle, wide, control):
            if tag not in ["race", "safe", "cover", "blend", "gatepath"]:
                continue
            p = q[e] + q[rev]
            for name, mask in [("all", eligible), ("open", eligible & opening)]:
                for cut in [0.12, 0.2, 0.25, 0.3, 0.4, 0.5]:
                    idx = np.flatnonzero(mask & (p >= cut))
                    order = idx[np.lexsort((-p[idx], t[idx], r[idx]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    if len(pick) < 5:
                        continue
                    hit = pick[actual[pick]]
                    s, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                    w = np.random.default_rng(1113).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)
                    lo, hi = np.quantile(w @ np.bincount(g, actual[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            scope=name,
                            tag=tag,
                            cut=cut,
                            possible=len(np.unique(r[mask & actual])),
                            rounds=len(np.unique(r[mask])),
                            calls=len(pick),
                            hits=len(hit),
                            false=len(pick) - len(hit),
                            correct=sum((q[e[hit]] > q[rev[hit]]) == y[hit]),
                            early=sum(a["yes"][i[pick]] & (dt[pick] <= 32)),
                            absent=sum(~a["yes"][i[pick]]),
                            trades=sum(a["reply"][i[hit]] <= 128),
                            observed=len(hit) / len(pick),
                            expected=p[pick].mean(),
                            lo=lo,
                            hi=hi,
                            median=np.median(dt[hit]) / 64 if len(hit) else np.nan,
                            second=sum(dt[hit] >= 64),
                        )
                    )
                    if k == "strict_" and tag == "blend" and cut == 0.2 and name == "open":
                        for group in [hit[dt[hit] >= 64], hit[a["reply"][i[hit]] <= 128], pick[~actual[pick]]]:
                            for j in group[np.argsort(-p[group])[:2]]:
                                h = i[j]
                                print(
                                    r[j],
                                    t[j],
                                    a["u"][e[j]],
                                    a["v"][e[j]],
                                    p[j],
                                    a["actor"][h],
                                    a["victim"][h],
                                    dt[j],
                                    a["reply"][h],
                                    a["responder"][h],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
