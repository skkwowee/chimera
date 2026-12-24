"""Score conditional and grid-level duel direction. First reads remove repeated looks at the same exchange."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateenjudge16 import replace
from crocoiteeuclasesateentime16 import OUT, compare, losses
from crocoiteeuclasetartanfit16 import data, folds, pairs, read, sat, store, weave


def tests():
    return [
        ("damage", "direction"),
        ("support", "damage"),
        ("strike", "damage"),
        ("mix", "damage"),
        ("richhit", "damage"),
        ("leanhit", "damage"),
        ("richhit", "richlethal"),
        ("richhit", "richall"),
        ("richhit", "strike"),
        ("richhit", "implied"),
        ("damage", "implied"),
        ("half", "implied"),
    ]


def main():
    b, d, src, n, *_ = data()
    a = read("data", weave)
    z = read("duel", store)
    f = read("focus", sat)
    hit = read("hit", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    raw = a["i"]
    actual = (a["actor"][raw] == a["u"]) & (a["victim"][raw] == a["v"])
    delay = a["dt"][i]
    left, right = hit["gun"][e], hit["gun"][rev]
    known = (left != right) & (np.minimum(left, right) <= delay)
    core = yes & (i < len(src))
    key = a["r"][i].astype(np.int64) * 10**7 + a["tick"][i] + delay
    ids = np.flatnonzero(core)
    order = ids[np.argsort(a["tick"][i[ids]])]
    first = order[np.unique(key[order], return_index=True)[1]]
    print(len(first), known[first].sum(), sum(known[first] & ((left[first] < right[first]) == y[first])))
    rows = []
    for k, _, _ in folds(b, src):
        p = f[k + "focusearly"] + f[k + "focuslate"]
        options = {tag[len(k) :]: q for tag, q in z.items() if tag.startswith(k)}
        options["implied"] = p[e] / (p[e] + p[rev])
        options["half"] = (options["richhit"] + options["implied"]) / 2
        vals = {tag: ((q - y) ** 2)[:, None] for tag, q in options.items()}
        for name, mask in [
            ("all", core),
            ("first", np.isin(np.arange(len(i)), first)),
            ("late", core & (delay > 32)),
            ("early", core & (delay <= 32)),
        ]:
            compare(rows, d, a["r"][i], mask, 0, name, k[:-1], vals, tests(), ["winner"])
        deploy = {
            tag: losses(replace(p, e, rev, q), e, rev, raw, actual)[: len(src), [1, 3]] for tag, q in options.items()
        }
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], deploy, tests(), ["side", "order"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanside.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
