"""Late selection diagnostics on as-of and retrospective slices."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, folds, pairs
from crocoiteeuclasenimesfit16 import data, path, pop, read, store, weave
from crocoiteeuclasenimeslink16 import options
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    field = read("field", pop)
    peek = read("peek", path)
    z = read("seed", store)
    pack = bank()
    i, u, v = a["i"], a["u"], a["v"]
    e, rev, *_ = pairs(a)
    other = np.empty_like(i)
    other[e], other[rev] = rev, e
    hit = (a["actor"][i] == u) & (a["victim"][i] == v)
    wall = a["wall0"][i, u, v]
    openable = peek["line"].any((1, 2))
    hidden = ~wall
    can = hidden & (openable | openable[other])
    gun, step = a["cues"][i, :, v].any(1).T
    smoke = a["smoke0"][i, u, v]
    flash = a["flash0"][i, u] > 0
    x = field["focus"]

    def pool(x):
        return np.bincount(i, x)

    key = a["r"].astype(np.int64) * 10**7 + a["tick"] + a["dt"]
    ids = np.flatnonzero(a["yes"] & (np.arange(len(a["r"])) < len(src)))
    order = ids[np.argsort(a["tick"][ids])]
    first = order[np.unique(key[order], return_index=True)[1]]
    rows = []
    for k, _, _ in folds(b, src):
        forecasts = {
            tag: q + p for tag, q, p, _ in options(a, k, pack, z) if tag in ["oxford", "main", "none", "wrong"]
        }
        plans = [("main", tag) for tag in ["oxford", "none", "wrong"]]
        vals = {name: pool((pr / pool(pr)[i] - hit) ** 2)[:, None] for name, pr in forecasts.items()}
        for label, mask in [
            ("wall", hidden),
            ("available", can),
            ("sealed", hidden & ~can),
            ("line", wall),
            ("smoke", smoke),
            ("flash", flash),
            ("gun", gun),
            ("step", step),
            ("quiet", ~gun & ~step),
            ("turned", x > 0.5),
        ]:
            take = np.isin(np.arange(len(a["r"])), first) & (pool(hit & mask) > 0)
            if k == "strict_":
                print(label, take.sum())
            if take.sum() < 40:
                continue
            compare(rows, d, a["r"], take, 0, label, k[:-1], vals, plans, ["actual"])
        for label, mask in [
            ("available", can),
            ("sealed", hidden & ~can),
            ("line", wall),
            ("quiet", ~gun & ~step),
            ("step", step),
            ("gun", gun),
        ]:
            scores = {name: pool(mask * (pr - hit) ** 2)[:, None] for name, pr in forecasts.items()}
            compare(rows, d, a["r"], np.arange(len(a["r"])) < len(src), 0, label, k[:-1], scores, plans, ["component"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenimesmechanism.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
