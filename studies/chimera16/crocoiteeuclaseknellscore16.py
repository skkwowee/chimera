"""Evaluate legal mixtures, isolated price updates and conditional ceiling diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import foam, losses, score, shift, units
from crocoiteeuclasejoltwin16 import store as jolt
from crocoiteeuclaseknellprice16 import OUT, SPLITS, load, load_data, store, truth

TAGS = ("full", "flat", "depth", "gear", "joint", "plus")


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, _ = load_data()
    groups = units(dict(r=ids), r, dict(all=f["keep"]))
    rows = []
    y = b["win"]
    with np.load(store("price")) as price, np.load(jolt("roll")) as net, np.load(foam("roster")) as ro:
        for split in SPLITS:
            k = split + "_"
            base = ro["192_" + k + "shape"]
            direct = price[k + "direct"]
            inlet = net[k + "inlet_law"]
            law = net[k + "guard_roundHalf_law"]
            vals = {"foam": losses(y, base), "direct": losses(y, direct), "cross": losses(y, price[k + "cross"])}
            residual = {}
            for name in TAGS:
                p = price[k + name]
                old = (p * inlet).sum(1)
                new = (p * law).sum(1)
                vals[name] = losses(y, new)
                vals[name + "Old"] = losses(y, old)
                vals[name + "Mix"] = losses(y, 0.5 * (base + new))
                vals[name + "Shift"] = losses(y, shift(base, new, old, 1))
                change = new - old
                residual[name] = np.c_[
                    2 * (old - y) * change,
                    change**2,
                    (new - y) ** 2 - (old - y) ** 2,
                    (new - y) ** 2 - ((truth(f) * p).sum(1) - y) ** 2,
                ]
            for ref in ("foam", "flat", "joint", "direct", "flatShift"):
                score(rows, d, groups, split, "price", vals, ["win", "log"], ref)
            residual["zero"] = np.zeros_like(residual["flat"])
            score(rows, d, groups, split, "decompose", residual, ["linear", "square", "change", "reveal"], "zero")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknellscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
