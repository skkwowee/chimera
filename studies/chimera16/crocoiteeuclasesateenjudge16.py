"""Evaluate duel direction conditional on participants and deployment without that oracle."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, compare, data, folds, losses, pairs, read, store, weave


def choices(k, z, stage, e, rev, window):
    p = stage[k + "motion" + window]
    mass = p[e] + p[rev]
    orig = p[e] / mass
    yield "implied", orig
    for tag in [
        "base",
        "aim",
        "old",
        "other",
        "history",
        "support",
        "fresh",
        "burst",
        "recent",
        "reassign",
        "turnswap",
        "flags",
    ]:
        yield tag, z[k + window + tag]
    yield "pooled", z[k + "allbase"]
    yield "pooledaim", z[k + "allaim"]
    yield "mix", (orig + z[k + window + "aim"]) / 2


def replace(q, e, rev, p):
    mass = q[e] + q[rev]
    out = np.zeros_like(q)
    out[e] = mass * p
    out[rev] = mass * (1 - p)
    return out


def tests():
    return [
        ("base", "implied"),
        ("base", "pooled"),
        ("aim", "pooledaim"),
        ("aim", "implied"),
        ("mix", "implied"),
        ("aim", "base"),
        ("aim", "old"),
        ("aim", "other"),
        ("history", "aim"),
        ("support", "history"),
        ("fresh", "history"),
        ("fresh", "flags"),
        ("fresh", "recent"),
        ("fresh", "turnswap"),
        ("fresh", "reassign"),
        ("burst", "history"),
    ]


def main():
    b, d, src, n, f = data()
    z = read("duel", store)
    stage = read("stage", store)
    a = read("data", weave)
    field = read("field", store)
    e, rev, yes, y = pairs(a)
    i = a["i"]
    j = i[e]
    pair = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    anycue = (field["fresh"][e].any(1) & ~field["wall"][e, 1]) | (field["fresh"][rev].any(1) & ~field["wall"][rev, 1])
    rows = []
    for k, _, _ in folds(b, src):
        for win in ["early", "late"]:
            early = win == "early"
            mask = yes & ((a["dt"][j] <= 32) == early) & (j < len(src))
            key = a["r"][j].astype(np.int64) * 10**7 + a["tick"][j] + a["dt"][j]
            ids = np.flatnonzero(mask)
            order = ids[np.argsort(a["tick"][j[ids]])]
            first = order[np.unique(key[order], return_index=True)[1]]
            probs = dict(choices(k, z, stage, e, rev, win))
            vals = {tag: ((p - y) ** 2)[:, None] for tag, p in probs.items()}
            for name, select in [
                ("all", mask),
                ("first", np.isin(np.arange(len(mask)), first)),
                ("blocked", mask & anycue),
            ]:
                compare(rows, d, a["r"][j], select, 0, win + name, k[:-1], vals, tests(), ["direction"])
            q = stage[k + "motion" + win]
            target = pair & ((a["dt"][i] <= 32) == early)
            deploy = {
                tag: losses(replace(q, e, rev, p), e, rev, i, target)[: len(src), [1, 3]] for tag, p in probs.items()
            }
            compare(rows, d, n["r"], n["r"] >= 0, 0, win + "grid", k[:-1], deploy, tests(), ["side", "order"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenjudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
