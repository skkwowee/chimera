"""Count first gun hits distinct from terminal bullets at one read per observed death."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT
from crocoiteeuclasetartanfit16 import data, pairs, read, store, weave


def main():
    _, d, src, *_ = data()
    a = read("data", weave)
    z = read("hit", store)["gun"]
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    key = a["r"][i].astype(np.int64) * 10**7 + a["tick"][i] + a["dt"][i]
    idx = np.flatnonzero(yes & (i < len(src)))
    order = idx[np.argsort(a["tick"][i[idx]])]
    first = order[np.unique(key[order], return_index=True)[1]]
    dt = a["dt"][i]
    lead = dt - np.minimum(z[e], z[rev])
    sole = z[e] != z[rev]
    correct = (z[e] < z[rev]) == y
    rows = []
    for tag, m in [
        ("all", lead >= 0),
        ("terminal", lead == 0),
        ("before", lead > 0),
        ("eighth", lead >= 8),
        ("quarter", lead >= 16),
        ("half", lead >= 32),
    ]:
        sub = first[m[first]]
        loc = sub[sole[sub]]
        ser, g = np.unique(d.series.to_numpy()[a["r"][i[loc]]], return_inverse=True)
        w = np.random.default_rng(510).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=3000)
        lo, hi = np.quantile(w @ np.bincount(g, correct[loc]) / (w @ np.bincount(g)), [0.025, 0.975])
        rows.append(
            dict(
                scope=tag,
                series=len(ser),
                events=len(sub),
                unique=len(loc),
                wins=sum(correct[loc]),
                share=correct[loc].mean(),
                lo=lo,
                hi=hi,
                trades=sum(a["reply"][i[loc]] <= 128),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanlead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
