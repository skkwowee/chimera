"""Score marked outcomes over the whole grid and conditional on the first observed duel."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, data, folds, generate, pairs, read, tests, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bank()
    e, rev, yes, y = pairs(a)
    i = a["i"]
    j = i[e]
    idx = np.flatnonzero(yes & (j < len(src)))
    order = idx[np.argsort(a["tick"][j[idx]])]
    key = a["r"][j].astype(np.int64) * 10**7 + a["tick"][j] + a["dt"][j]
    first = order[np.unique(key[order], return_index=True)[1]]
    actual = np.where(a["yes"], np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
    traded = a["reply"] <= 128
    target = (a["u"] == a["actor"][i]) & (a["v"] == a["victim"][i])
    eligible = np.isin(np.where(y, e, rev), pack[1]["edge"])
    rows = []

    def pool(x):
        return np.bincount(i, x)

    sign = np.where(a["u"] < 5, 1.0, -1.0)
    for k, _, _ in folds(b, src):
        vals = {}
        cond = {}
        for tag, early, late, rate in generate(a, k, pack):
            q = early + late
            prob = q[e] / (q[e] + q[rev])
            ret = rate[np.where(y, e, rev)]
            cond[tag] = np.c_[(prob - y) ** 2, (ret - traded[j]) ** 2]
            margin = pool(q * sign) - actual
            net = pool(q * sign * (1 - rate)) - actual * (~traded)
            reply = pool(q * rate) - traded
            loss = (pool(q) - a["yes"]) ** 2
            for p, when in [(early, a["dt"] <= 32), (late, a["dt"] > 32)]:
                mark = target & when[i]
                loss += pool((p * rate - (mark & traded[i])) ** 2 + (p * (1 - rate) - (mark & ~traded[i])) ** 2)
            vals[tag] = np.c_[margin**2, net**2, reply**2, loss][: len(src)]
        for scope, pick in [
            ("first", first),
            ("eligible", first[eligible[first]]),
            ("early", idx[a["dt"][j[idx]] <= 32]),
            ("late", idx[a["dt"][j[idx]] > 32]),
        ]:
            compare(
                rows,
                d,
                a["r"][j],
                np.isin(np.arange(len(j)), pick),
                0,
                scope,
                k[:-1],
                cond,
                tests(),
                ["direction", "reply"],
            )
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], vals, tests(), ["signed", "net", "return", "marked"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselyonscore.csv", index=False, float_format="%.10f")
    print(len(first), eligible[first].sum(), traded[j[first]].sum())


if __name__ == "__main__":
    main()
