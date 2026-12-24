"""Reconcile actor-first and victim-first forecasts on a common grid of directed duels."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoscore16 import OUT, add, compare, data, dimity, folds, pop, read, store, weave


def grid():
    return tuple(read(name, store) for name in ["fit", "actor", "target", "help"]) + (read("victim", dimity),)


def mixture(k, f, bank):
    who, actor, target, _, victim = bank
    h = f["h"]
    s, t = f["sender"], f["receiver"]
    i = h[s]
    base = victim[k + "joint"][t] * who[k + "motion"]
    flip = actor[k + "joint"][s] * target[k + "motion"]
    yield "victim", base
    yield "actor", flip
    yield "avg", (base + flip) / 2
    for tag in ["shape", "wrong", "earlier", "cue"]:
        yield "actor" + tag, actor[k + tag][s] * target[k + "motion"]
    for tag in ["base", "now", "wrong", "lag", "history", "cue", "swap"]:
        yield "target" + tag, actor[k + "joint"][s] * target[k + tag]
    # Log pooling including the shared no-event category.
    mass = np.bincount(i, base)
    other = np.bincount(i, flip)
    null = np.sqrt((1 - mass) * (1 - other))
    root = np.sqrt(base * flip)
    yield "log", root / (np.bincount(i, root) + null)[i]
    for name, key in [("fromactor", s), ("fromvictim", t)]:
        choice = flip if name == "fromactor" else base
        yield name, choice / np.bincount(i, choice)[i] * (mass if name == "fromactor" else other)[i]
        yield name + "share", root / np.bincount(key, root)[key] * np.bincount(key, choice)[key]


def tests():
    return (
        [
            ("actor", "victim"),
            ("avg", "victim"),
            ("avg", "actor"),
            ("log", "avg"),
            ("log", "victim"),
            ("fromactor", "victim"),
            ("fromvictim", "victim"),
            ("fromactorshare", "actor"),
            ("fromvictimshare", "victim"),
        ]
        + [
            ("actor", x)
            for x in [
                "actorshape",
                "actorwrong",
                "actorearlier",
                "actorcue",
                "targetbase",
                "targetnow",
                "targetwrong",
                "targetlag",
            ]
        ]
        + [("targethistory", "actor"), ("targetcue", "targethistory"), ("targetcue", "targetswap")]
    )


def main():
    b, d, src, n, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    bank = grid()
    helping = bank[3]
    i, u, v = a["i"], a["u"], a["v"]
    s, t = f["sender"], f["receiver"]
    h = f["h"]
    y = (a["actor"][i] == u) & (a["victim"][i] == v)
    delta = a["reply"] <= 128
    size = len(src)
    eligible = np.bincount(i, y * (f["space"][t, 1] > 1))[:size] > 0
    key = n["r"].astype(np.int64) * 10**7 + n["tick"] + a["dt"][:size]
    idx = np.flatnonzero(eligible)
    order = idx[np.argsort(n["tick"][idx])]
    first = order[np.unique(key[order], return_index=True)[1]]
    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        rate = add(helping["edge"], helping[k + "motion"], len(i))
        for tag, q in mixture(k, f, bank):
            err = q - y
            event = np.bincount(i, err) ** 2
            side = np.bincount(2 * i + u // 5, err).reshape(-1, 2)
            actor = np.bincount(h, np.bincount(s, err) ** 2)
            victim = np.bincount(h, np.bincount(t, err) ** 2)
            trade = (np.bincount(i, q * rate) - delta) ** 2
            cond = np.bincount(i, (q / np.bincount(s, q)[s] - y) ** 2 * (u == a["actor"][i]))
            vals[tag] = np.c_[
                event,
                event + (side**2).sum(1),
                event + actor,
                event + victim,
                event + np.bincount(i, err**2),
                trade,
                cond,
            ][:size]
        compare(
            rows,
            d,
            n["r"],
            n["r"] >= 0,
            0,
            "all",
            k[:-1],
            {name: w[:, :6] for name, w in vals.items()},
            tests(),
            ["time", "side", "actor", "victim", "pair", "trade"],
        )
        sel = [("actor", "target" + tag) for tag in ["base", "now", "wrong", "lag"]] + tests()[-3:]
        for name, mask in [("given", eligible), ("first", np.isin(np.arange(size), first))]:
            compare(
                rows, d, n["r"], mask, 0, name, k[:-1], {name: w[:, 6:] for name, w in vals.items()}, sel, ["target"]
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicoblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
