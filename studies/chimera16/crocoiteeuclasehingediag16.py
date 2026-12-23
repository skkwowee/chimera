"""Condition only for diagnostic scoring. The given-time model uses realized time here only."""

import numpy as np
import pandas as pd
from crocoiteeuclasehingeduel16 import OUT, SPLITS, labels, load, store
from crocoiteeuclasehingescore16 import ember, glint, losses, score, units, unpack


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ember("pair")) as f:
        row, j, y = labels(f)
        t = f["times"][row, 0]
    with np.load(store("field")) as a:
        age = a["age"][row]
    met = units(dict(r=ids), r[row], dict(all=t > 0, fresh=age <= 32, old=age > 32, fast=t <= 32, later=t > 32))
    rows = []
    with np.load(store("time")) as tm, np.load(store("kit")) as k, np.load(glint("align")) as net:
        for split in SPLITS:
            key = split + "_"
            _, base = unpack(net[key + "half_first"])
            vals = {}
            for name in ("glint", "turn", "time", "blind", "flat", "reverse", "flip", "given"):
                if name == "glint":
                    p = base[row, j]
                elif name == "turn":
                    p = k[key + name][row, j]
                elif name == "given":
                    p = tm[key + name]
                else:
                    p = tm[key + name][row, j]
                vals[name] = np.c_[losses(y.astype(float), p), ((p >= 0.5) != y).astype(float)]
            for ref in ("turn", "glint"):
                score(rows, d, met, split, "duel", vals, ["brier", "log", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehingediag.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
