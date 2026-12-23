"""Can conditional skill survive selection by a shared forecast gate?"""

import numpy as np
import pandas as pd
from crocoitespodumenesplice16 import FILE, NET, OUT, development, models, parts, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q, s, y = a["q"], a["s"], a["y"]
        meta = dict(r=z["r"][s])
        truth = y[:, :3].sum(1)
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, split)
            risk = b[split + "_direct"][:, 7].astype(float)
            masks = {f"cut{cut}": risk >= cut for cut in (0.1, 0.25, 0.5, 0.75)}
            masks["low"] = risk < 0.1
            groups = units(meta, q, masks)
            conditional = units(meta, q, {k: v & (y[:, 7] > 0) for k, v in masks.items()})
            dec = {k: parts(pp[k])[:, 1] for k in ("trees", "flats")}
            outputs = {k: p * risk for k, p in dec.items()}
            outputs["independent"] = pp["ind_full"][:, :3].sum(1)
            outputs["flat_joint"] = pp["flats"][:, :3].sum(1)
            outputs["tree_joint"] = pp["trees"][:, :3].sum(1)
            for panel, unit, preds in (("conditional", conditional, dec), ("all", groups, outputs)):
                costs = {k: ((p - truth) ** 2)[:, None] for k, p in preds.items()}
                score(rows, d, unit, split, panel, costs, ["decisive"], "trees")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenegate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
