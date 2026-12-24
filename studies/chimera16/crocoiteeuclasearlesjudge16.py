"""Conditional and full-grid comparisons for joint sweeps and blocked pairs."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, pairs, path, read, store, weave
from crocoiteeuclaselyonlink16 import bank, generate
from crocoiteeuclasesateentime16 import OUT, compare


def score(key, tests):
    b, d, src, n, f = data()
    a = read("data", weave)
    z = read(key, path)
    pack = bank()
    e, rev, *_ = pairs(a)
    i, u, v = a["i"], a["u"], a["v"]
    back = np.empty_like(i)
    back[e], back[rev] = rev, e
    blocked = ~a["wall0"][i, u, v]
    single = read("diagonal", store)["line"].any((1, 2))
    mobile = read("double", path)["line"].any((1, 2, 3))
    can = single | single[back]
    r = a["r"]
    ids = np.flatnonzero(a["yes"] & (np.arange(len(r)) < len(src)))
    order = ids[np.argsort(a["tick"][ids])]
    event = r.astype(np.int64) * 10**7 + a["tick"] + a["dt"]
    first = order[np.unique(event[order], return_index=True)[1]]
    hit = (a["actor"][i] == u) & (a["victim"][i] == v)
    rows = []

    def pool(x):
        return np.bincount(i, x)

    for k, _, _ in folds(b, src):
        _, q, p, rate = next(t for t in generate(a, k, pack) if t[0] == "oxford")
        total = pool(q + p)
        cond = {}
        grid = {}
        models = {name[len(k) :]: (q + p + x * total[i]) / 2 for name, x in z.items() if name.startswith(k)}
        models["oxford"] = q + p
        for tag, x in models.items():
            cond[tag] = pool((x / total[i] - hit) ** 2)[:, None]
            err = (x - hit) ** 2
            grid[tag] = np.c_[
                pool(err) + (total - a["yes"]) ** 2,
                pool(err * blocked * ~can * mobile),
                pool(err * blocked * ~can * ~mobile),
                (pool(x * rate) - (a["reply"] <= 128)) ** 2,
            ]
        compare(
            rows,
            d,
            r,
            np.arange(len(r)) < len(src),
            0,
            "grid",
            k[:-1],
            grid,
            tests,
            ["order", "opened", "sealed", "trade"],
        )
        for scope, mask in [
            ("first", i >= 0),
            ("single", blocked & can),
            ("double", blocked & ~can & mobile),
            ("neither", blocked & ~can & ~mobile),
        ]:
            take = np.isin(np.arange(len(r)), first) & (pool(hit & mask) > 0)
            if k == "strict_":
                print(scope, take.sum())
            if take.sum() > 30:
                compare(rows, d, r, take, 0, scope, k[:-1], cond, tests, ["conditional"])
    return rows


if __name__ == "__main__":
    rows = score(
        "joint",
        [("both", tag) for tag in ["zero", "space", "other", "oxford"]] + [("mixed", "zero"), ("mixed", "both")],
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesjudge.csv", index=False, float_format="%.10f")
