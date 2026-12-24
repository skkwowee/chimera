"""Score killer, responder and linked marks on all scheduled reads. Condition only for diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicofit16 import data, folds, pop, read, store, weave
from crocoiteeuclasedimitysupport16 import store as dimity
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def add(h, y, n):
    return np.bincount(h, y, minlength=n)


def models():
    yield "flat", "flat", "base"
    for tag in ["base", "now", "motion", "lag", "cue"]:
        yield tag, tag, tag
    for tag in ["base", "now", "swap", "back", "lag", "cue"]:
        yield "assist" + tag, "motion", tag
    for tag in ["base", "now", "wrong", "lag", "cue", "flat"]:
        yield "killer" + tag, tag, "motion"


def tests():
    return [
        ("motion", t)
        for t in [
            "flat",
            "base",
            "now",
            "lag",
            "assistnow",
            "assistswap",
            "assistback",
            "assistlag",
            "killernow",
            "killerwrong",
            "killerlag",
            "killerflat",
        ]
    ] + [("cue", "motion"), ("assistcue", "motion"), ("killercue", "motion")]


def links(a, f, k, who, helping, prior):
    receiver = f["receiver"]
    edge = helping["edge"]
    for name, u, v in models():
        q = who[k + u] if u != "flat" else 1 / np.bincount(receiver)[receiver]
        pair = prior[receiver] * q
        resp = helping[k + v]
        triple = pair[edge] * resp
        yield name, q, pair, triple


def main():
    b, d, src, n, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    who = read("fit", store)
    helping = read("help", store)
    prior = read("victim", dimity)
    edge = helping["edge"]
    i, u, v = a["i"], a["u"], a["v"]
    g = i[edge]
    j = a["u"][helping["idx"]]
    response = f["sender"][helping["idx"]]
    h, p = f["h"], f["j"]
    y = a["yes"][i] & (a["actor"][i] == u) & (a["victim"][i] == v)
    traded = a["reply"] <= 128
    mark = y[edge] & (a["responder"][g] == j)
    np.testing.assert_array_equal(np.bincount(g, mark, minlength=len(traded)), traded)
    np.testing.assert_array_equal(np.bincount(i, y), a["yes"])
    eligible = a["yes"][: len(src)] & (np.bincount(i, y * (f["space"][f["sender"], 1] > 1))[: len(src)] > 0)
    multi = np.bincount(h, (p == a["victim"][h]) * (f["space"][:, 1] > 2))[: len(src)] > 0
    key = n["r"].astype(np.int64) * 10**7 + n["tick"] + a["dt"][: len(src)]
    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        for tag, q, pair, triple in links(a, f, k, who, helping, prior[k + "joint"]):
            hit = pair - y
            killer = np.bincount(i, ((q - y) ** 2) * (v == a["victim"][i]))
            change = triple - mark
            total = add(g, change, len(traded))
            responder = add(response, change, len(h))
            stay = hit - add(edge, change, len(i))
            pairloss = np.bincount(i, hit**2) + np.bincount(i, hit) ** 2
            linked = np.bincount(i, stay**2) + np.bincount(i, hit) ** 2 + add(g, change**2, len(traded))
            cond = np.bincount(
                h,
                (
                    add(response, triple, len(h)) / np.maximum(add(g, triple, len(traded))[h], 1e-15)
                    - add(response, mark, len(h))
                )
                ** 2,
            )
            vals[tag] = np.c_[killer, pairloss, total**2, total**2 + np.bincount(h, responder**2), linked, cond][
                : len(src)
            ]
        for scope, mask, cols, names in [
            ("all", n["r"] >= 0, [1, 2, 3, 4], ["pair", "trade", "slot", "linked"]),
            ("killer", eligible, [0], ["actor"]),
            ("reply", multi & traded[: len(src)], [5], ["responder"]),
        ]:
            t = tests()
            if scope != "all":
                t = [z for z in t if scope != "killer" or "assist" not in "".join(z)]
                idx = np.flatnonzero(mask)
                order = idx[np.argsort(n["tick"][idx])]
                first = order[np.unique(key[order], return_index=True)[1]]
                compare(
                    rows,
                    d,
                    n["r"],
                    np.isin(np.arange(len(src)), first),
                    0,
                    "first_" + scope,
                    k[:-1],
                    {name: w[:, cols] for name, w in vals.items()},
                    t,
                    names,
                )
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], {name: w[:, cols] for name, w in vals.items()}, t, names)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicoscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
