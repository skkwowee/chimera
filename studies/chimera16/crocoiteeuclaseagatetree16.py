"""Score the exact event tree used in training against direct state and frozen sequence."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagatejoint16 import FILE, MODES, OUT, SPLITS
from crocoiteeuclaseagatetable16 import FILE as TABLE
from crocoiteeuclasesphenescore16 import GRID, counts, graph, labels, law, load, losses, price, score


def main():
    b, z, d, _ = load()
    trade, repeat, t, groups, tie = labels(b, z)
    f, g, *_ = graph(b)
    lost = (f.astype(int) + g).reshape(-1, 2, 25).sum(2)
    margin = lost[:, 1] - lost[:, 0]
    rows = []
    with np.load(FILE) as a, np.load(TABLE) as prices:
        for split in SPLITS:
            table, state = price(b, lost, tie, split)
            np.testing.assert_allclose(table, prices[split][b[split + "_te"].argmax(0), np.arange(len(t))], atol=1e-7)
            val = {}
            win = {"state": losses(b["win"], state)}
            for mode in MODES:
                seq = a[split + "_" + mode + "_seq"]
                x = law(b, seq)
                pm = counts(x)
                expected = pm @ (GRID[:, 1] - GRID[:, 0])
                predicted = (pm * table).sum(1)
                win[mode] = losses(b["win"], predicted)
                val[mode] = np.c_[
                    (x[:, :, 1].sum(1) - trade) ** 2,
                    (x[:, :, 2].sum(1) - repeat) ** 2,
                    (expected - margin) ** 2,
                    ((x[:, :, 0] - f) ** 2).sum(1),
                ]
            for ref in ("instant", "medium"):
                score(rows, d, {"all": groups["all"]}, split, "price", win, ["win", "log"], ref)
                score(rows, d, {"all": groups["all"]}, split, "tree", val, ["trade", "repeat", "margin", "link"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseagatetree.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
