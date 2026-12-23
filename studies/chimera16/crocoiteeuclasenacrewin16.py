"""Integrate first-two probabilities with fold-specific prices learned
from the first two victims. Never condition a forecast on realized counts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load, losses, score
from crocoiteeuclaselapisisolate16 import FILE as PRICE
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclasemicanet16 import FILE as NET
from crocoiteeuclasemicatrade16 import FILE as TRADE
from crocoiteeuclasenacrechain16 import FILE as CHAIN
from crocoiteeuclasenacrechain16 import graph
from crocoiteeuclasenacretwo16 import FILE, MODES, OUT, SPLITS

GRID = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [0, 2], [1, 1]])


def price(b, split, tie, actual):
    table = np.zeros((len(tie), 6))
    design = 4 * np.stack([GRID[:, 1] - GRID[:, 0], GRID.sum(1)], 1)
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        tr = tr & ~tie
        xx, st = m.transform(b["state"], tr)
        beta = m.logistic(np.c_[xx, actual[tr] @ design], b["win"][tr], penalty=120)
        table[te] = m.expit((st(b["state"][te]) @ beta[:-2])[:, None] + design @ beta[-2:])
    return table


def main():
    b, z, d, plan = load()
    trade, _, times, units, tie = labels(b, z)
    first, second = graph(b)[:2]
    count = (first.astype(int) + second).reshape(-1, 2, 25).sum(-1)
    actual = (count[:, None] == GRID).all(2).astype(float)
    assert (actual.sum(1) == 1).all()
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f, np.load(NET) as c, np.load(TRADE) as r, np.load(CHAIN) as g:
        for split in SPLITS:
            key = split + "_"
            table = price(b, split, tie, actual)
            values = {}
            for name in MODES:
                v = a[key + name + "_law"].astype(float)
                if name == "shared":
                    np.testing.assert_allclose(v[:, 0], g[key + name], atol=1e-6)
                p = v[:, 1:]
                values[name] = np.c_[
                    losses(b["win"], (p * table).sum(1)),
                    losses(trade.astype(float), v[:, 0]),
                    ((p - actual) ** 2).sum(1),
                ]
            net = c[key + "one"]
            win = (net[:, 39:] * f[key + "volume_price"]).sum(1)
            values["roster"] = np.c_[
                losses(b["win"], win), losses(trade.astype(float), r[key + "one"][:, 3, 0]), np.zeros(len(win))
            ]
            for ref in ("shared", "roster"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "price",
                    {k: v[:, :2] for k, v in values.items()},
                    ["win", "nll"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"all": units["all"]},
                    split,
                    "trade",
                    {k: v[:, 2:4] for k, v in values.items()},
                    ["trade", "log"],
                    ref,
                )
            score(
                rows,
                d,
                {"all": units["all"]},
                split,
                "counts",
                {k: v[:, 4:] for k, v in values.items() if k != "roster"},
                ["joint"],
                "shared",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenacrewin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
