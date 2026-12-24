"""Evaluate actual participant queries and integrated opening forecasts separately."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, folds, generate
from crocoiteeuclasenimesfit16 import data, pop, read, store, weave
from crocoiteeuclasesateentime16 import OUT, compare


def tests(role):
    other = "actor" if role == "killer" else "target"
    return [
        ("motion", "now"),
        ("view", "motion"),
        ("view", other),
        ("view", "flipped"),
        ("all", "motion"),
        ("all", "free"),
        ("all", "swap" + other),
        ("all", "noaim"),
        ("all", "noray"),
        ("swing", "all"),
        ("swing", "lag"),
        ("swing", "wrong"),
        ("cue", "all"),
        ("cue", "fake"),
        ("all", "oxford"),
        ("motion", "oxford"),
    ]


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    field = read("field", pop)
    pack = bank()
    z = read("fit", store)
    i = a["i"]
    r = a["r"]
    hit = (a["u"] == a["actor"][i]) & (a["v"] == a["victim"][i])
    key = r.astype(np.int64) * 10**7 + a["tick"] + a["dt"]
    pick = np.flatnonzero(a["yes"] & (np.arange(len(r)) < len(src)))
    rows = []
    for k, _, _ in folds(b, src):
        _, q, p, rate = next(t for t in generate(a, k, pack) if t[0] == "oxford")
        for role, group in [("killer", "receiver"), ("victim", "sender")]:
            h = field[group]
            mass = np.bincount(h, p + q)[h]
            models = {tag[len(k + role) :]: x for tag, x in z.items() if tag.startswith(k + role)}
            models["oxford"] = (q + p) / mass
            observed = np.bincount(h, hit)[h] > 0
            multi = np.bincount(i, (np.bincount(h)[h] > 1) & hit) > 0
            cond = {}
            grid = {}

            def pool(x):
                return np.bincount(i, x)

            for tag, x in models.items():
                np.testing.assert_allclose(np.bincount(h, x), 1, atol=1e-6)
                cond[tag] = pool((x - hit) ** 2 * observed)[:, None]
                joint = x * mass
                grid[tag] = np.c_[
                    pool((joint - hit) ** 2) + (pool(joint) - a["yes"]) ** 2,
                    (pool(joint * rate) - (a["reply"] <= 128)) ** 2,
                ]
            for mode, sign in [("first", 1), ("last", -1)]:
                order = pick[np.argsort(sign * a["tick"][pick].astype(np.int64))]
                idx = order[np.unique(key[order], return_index=True)[1]]
                mask = np.isin(np.arange(len(r)), idx) & multi
                if k == "strict_":
                    print(role, mode, mask.sum(), np.median(a["dt"][mask]))
                compare(rows, d, r, mask, 0, mode, k[:-1], cond, tests(role), [role])
            compare(
                rows, d, r, np.arange(len(r)) < len(src), 0, "grid", k[:-1], grid, tests(role), [role, role + "trade"]
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenimesscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
