"""Paired scores for exact tick predictions, weighting rounds equally."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflanknet16 import DATA, development, sample
from crocoiteeuclaseflanknet16 import FILE as NET
from crocoitefeedscore16 import OUT, first, norm, score, units

SPLITS = ("strict", "teams", "maps")


def plans(z, b):
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    init = np.zeros(len(r), bool)
    init[first(r, z["t"][s], s >= 0, s * 0)] = True
    seen = b["now"][:, :, 2].any(1)
    meta = dict(r=ids)
    plan = units(meta, r, dict(all=s >= 0, first=init, hidden=~seen))
    known = units(meta, r, dict(reply=b["y"].any(1)))
    return plan, known


def evaluate(rows, d, plans, b, split, bank, refs):
    plan, known = plans
    y = b["y"]
    costs = {}
    rank = {}
    for k, p in bank.items():
        v = norm(p)
        assert not v[~b["live"]].any()
        reply = (v.sum(1) - y.sum(1)) ** 2
        actor = ((v - y) ** 2).sum(1)
        prob = np.where(y.any(1), (v * y).sum(1), 1 - v.sum(1))
        costs[k] = np.c_[reply, actor, -np.log(prob.clip(1e-12))]
        top = v == v.max(1, keepdims=True)
        rank[k] = (1 - (top * y).sum(1) / top.sum(1))[:, None]
    for ref, others in refs.items():
        keys = dict.fromkeys([ref, *others])
        score(rows, d, plan, split, "response", {k: costs[k] for k in keys}, ["reply", "responder", "nll"], ref)
        score(rows, d, known, split, "identity", {k: rank[k] for k in keys}, ["error"], ref)


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(NET) as f:
        b = dict(data)
        plan = plans(z, b)
        for split in SPLITS:
            key = split + "_"
            bank = {k[len(key) :]: f[k] for k in f if k.startswith(key)}
            evaluate(
                rows,
                d,
                plan,
                b,
                split,
                bank,
                dict(
                    full=list(bank), move=["independent", "wrong", "stale", "own", "split", "history", "turn", "close"]
                ),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
