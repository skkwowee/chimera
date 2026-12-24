"""Replace the participant distribution, holding each snapshot's event probability fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, folds, generate, pairs
from crocoiteeuclasenimesfit16 import data, read, store, weave
from crocoiteeuclasesateentime16 import OUT, compare


def judge(key, name, tests):
    b, d, src, n, f = data()
    a = read("data", weave)
    z = read(key, store)
    pack = bank()
    e, rev, yes, y = pairs(a)
    i = a["i"]
    r = a["r"]
    sign = np.where(a["u"] < 5, 1.0, -1.0)
    hit = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    target = np.where(a["yes"], np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
    trade = a["reply"] <= 128
    keyid = r.astype(np.int64) * 10**7 + a["tick"] + a["dt"]
    pick = np.flatnonzero(a["yes"] & (np.arange(len(r)) < len(src)))
    order = pick[np.argsort(a["tick"][pick])]
    first = order[np.unique(keyid[order], return_index=True)[1]]
    rows = []

    def pool(x):
        return np.bincount(i, x)

    for k, _, _ in folds(b, src):
        _, q, p, rate = next(t for t in generate(a, k, pack) if t[0] == "oxford")
        total = pool(q + p)
        vals = {}
        cond = {}
        models = {"oxford": q + p}
        for tag, share in z.items():
            if not tag.startswith(k):
                continue
            tag = tag[len(k) :]
            models[tag] = share * total[i]
            models["mix" + tag] = (q + p + models[tag]) / 2
        for tag, x in models.items():
            np.testing.assert_allclose(pool(x), total, atol=1e-6)
            cond[tag] = pool((x / total[i] - hit) ** 2)[:, None]
            err = x - hit
            event = (total - a["yes"]) ** 2
            pair = np.bincount(i[e], (err[e] + err[rev]) ** 2)
            vals[tag] = np.c_[
                event + pool(err**2),
                event + pair,
                (pool(x * sign) - target) ** 2,
                (pool(x * rate) - trade) ** 2,
                (pool(x * sign * (1 - rate)) - target * (~trade)) ** 2,
            ]
        compare(
            rows,
            d,
            r,
            np.arange(len(r)) < len(src),
            0,
            "grid",
            k[:-1],
            vals,
            tests,
            ["ordered", "pair", "signed", "trade", "net"],
        )
        for scope, idx in [("first", first), ("early", pick[a["dt"][pick] <= 32]), ("late", pick[a["dt"][pick] > 32])]:
            compare(rows, d, r, np.isin(np.arange(len(r)), idx), 0, scope, k[:-1], cond, tests, ["match"])
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasenimes" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    judge(
        "net",
        "judge",
        [(tag + str(t), "oxford") for tag in ["main", "mixmain", "cue", "mixcue"] for t in (20, 50, 100)],
    )
