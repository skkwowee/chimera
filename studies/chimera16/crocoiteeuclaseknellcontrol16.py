"""Separate regularization, blending and direction from event-price interactions."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellprice16 import OUT, SPLITS, load, load_data, store
from crocoiteeuclaseknellscore16 import foam, jolt, losses, score, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, _ = load_data()
    groups = units(dict(r=ids), r, dict(all=f["keep"]))
    rows = []
    y = b["win"]
    with np.load(store("scale")) as price, np.load(jolt("roll")) as net, np.load(foam("roster")) as ro:
        for split in SPLITS:
            k = split + "_"
            base = ro["192_" + k + "shape"]
            law = net[k + "guard_roundHalf_law"]
            swap = law[:, [0, 2, 1, 7, 8, 9, 10, 3, 4, 5, 6]]
            vals = {"foam": losses(y, base)}
            for penalty in (35, 70, 120, 240, 480):
                for name in ("state", "direct", "flat", "joint"):
                    tag = name + str(penalty)
                    p = price[k + tag]
                    new = p if p.ndim == 1 else (p * law).sum(1)
                    vals[tag] = losses(y, new)
                    vals[tag + "Mix"] = losses(y, 0.5 * (base + new))
                    if tag == "joint120":
                        vals["balanced"] = losses(y, (p * 0.5 * (law + swap)).sum(1))
                        vals["quiet"] = losses(y, p[:, 0])
            for ref in ("foam", "direct120Mix", "joint120", "state120"):
                score(rows, d, groups, split, "scale", vals, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknellcontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
