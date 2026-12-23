"""Evaluate the responder and exact triple under the ordered head alone."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseopalscore16 import graph, labels, law, load, score
from crocoiteeuclasepearlhear16 import FILE as HEAR
from crocoiteeuclasepearlsense16 import FILE as SENSE
from crocoiteeuclasepearlsense16 import OUT, SPLITS
from crocoitefeedscore16 import units


def triple(h, parts):
    normal, reply, again = parts
    a, b = np.where(reply)
    allowed = reply | normal | again
    e = h.astype(float)
    first = e / (1 + e.sum(1, keepdims=True))
    prob = (first / (1 + e @ allowed.T))[:, a] * e[:, b]
    np.testing.assert_allclose(prob.sum(1), law(e, allowed, reply)[0], atol=1e-10)
    responder = (1 - (b // 25)) * 5 + b % 5
    return prob, prob @ np.eye(10)[responder]


def metrics(actual, prob):
    total = prob.sum(1)
    target = actual.sum(1)
    p = prob / total.clip(1e-100)[:, None]
    correct = (p * actual).sum(1)
    best = p == p.max(1, keepdims=True)
    return np.c_[
        ((actual - prob) ** 2).sum(1) + (total - target) ** 2,
        -np.log(correct.clip(1e-12)),
        1 - (best * actual).sum(1) / best.sum(1),
    ]


def main():
    rows = []
    b, z, d, _ = load()
    trade, _, _, groups, tie = labels(b, z)
    first, second, _, _, *parts = graph(b)
    a, c = np.where(parts[1])
    actual = first[:, a] & second[:, c]
    i, g, *_ = order(b)
    actor = trade[:, None] & (g[:, 1, None] == np.arange(10))
    np.testing.assert_array_equal(actual.sum(1), trade.astype(int))
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(OUT / "demosound-local.npz") as f:
        covered = f["available"][ids][r].astype(bool)
    plans = units(dict(r=ids), r, dict(all=~tie, covered=covered & ~tie, trades=trade))
    print(len(r), covered.sum(), len(ids), np.unique(r[covered]).size)
    with np.load(SENSE) as s, np.load(HEAR) as h:
        for split in SPLITS:
            costs = {}
            for bank, modes in [
                (s, ["step", "pad", "fixed", "source", "turn", "wrong", "stale", "hidden", "shot"]),
                (h, ["inside", "outside", "move", "both", "swap", "past", "ally", "quiet", "isolated", "damage"]),
            ]:
                for mode in modes:
                    t, p = triple(bank[split + "_" + mode + "_seq"], parts)
                    costs[mode] = np.c_[metrics(actual, t), metrics(actor, p), (p.sum(1) - trade) ** 2]
            for ref in ("step", "inside"):
                score(
                    rows,
                    d,
                    {k: plans[k] for k in ("all", "covered")},
                    split,
                    "future",
                    {k: v[:, [0, 3, 6]] for k, v in costs.items()},
                    ["triple", "actor", "trade"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"trades": plans["trades"]},
                    split,
                    "given",
                    {k: v[:, [1, 2, 4, 5]] for k, v in costs.items()},
                    ["triple_log", "triple_miss", "actor_log", "actor_miss"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearltrio.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
