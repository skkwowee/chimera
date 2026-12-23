"""Compare roster, trade timing and price changes against a matched refit."""

import crocoiteeuclaseopalnet16 as net
import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import BOARD, NAMES, common, costs, load, losses, score, targets
from crocoiteeuclaselapisisolate16 import FILE as PRICE
from crocoiteeuclasemicanet16 import FILE as NET
from crocoiteeuclasemicanet16 import OUT, SPLITS
from crocoiteeuclasemicatrade16 import solve
from crocoiteeuclasenacrechain16 import FILE as CHAIN
from crocoiteeuclasenacrechain16 import graph


def law(h, allowed, reply):
    e = h.astype(float)
    p = e / (1 + e.sum(1, keepdims=True))
    total = e @ allowed.T
    second = p / (1 + total)
    return (second * (e @ reply.T)).sum(1), (second * total).sum(1)


def evaluate(model, refnames, stem, prefix="crocoiteeuclaseopal"):
    b, z, d, plan = load()
    y = targets(b)
    _, _, _, _, normal, reply, again = graph(b)
    allowed = normal | reply | again
    trade, _, times, units, _ = labels(b, z)
    second = times[:, 1] <= 128
    rows = []
    with np.load(PRICE) as f, np.load(BOARD) as c, np.load(model.FILE) as a, np.load(NET) as r, np.load(CHAIN) as seq:
        for split in SPLITS:
            key = split + "_"
            values = {}
            event = {}
            if model is net:
                np.testing.assert_array_equal(a[key + "base"], r[key + "one"])
            for mode in [*model.MODES, "one"]:
                p = (r if mode == "one" else a)[key + mode]
                v = costs(b, y, common(p[:, :39]), c[key + "base_table"])
                price = (p[:, 39:] * f[key + "volume_price"]).sum(1)
                values[mode] = np.c_[v, (price - b["win"]) ** 2]
                if mode == "one":
                    continue
                u, t = law(a[key + mode + "_seq"], allowed, reply)
                exact = solve(a[key + mode + "_rate"])[:, 3, :]
                event[mode] = np.c_[
                    losses(trade.astype(float), u),
                    losses(trade.astype(float), exact[:, 0]),
                    (t - second) ** 2,
                    (exact[:, 3] - second) ** 2,
                ]
            shared = seq[key + "shared_law"]
            pair = losses(trade.astype(float), shared[:, 0])
            sq = (shared[:, 2] - second) ** 2
            event["chain"] = np.c_[pair, pair, sq, sq]
            for ref in [refnames[0], "chain"]:
                score(
                    rows,
                    d,
                    {"untied": units["all"]},
                    split,
                    stem,
                    event,
                    ["ordered", "ordered_log", "continuous", "continuous_log", "second", "two"],
                    ref,
                )
            for ref in refnames:
                score(rows, d, {"all": plan["all"]}, split, stem, values, [*NAMES, "volume"], ref)
    pd.DataFrame(rows).to_csv(OUT / (prefix + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(net, ["base", "shared"], "score")
