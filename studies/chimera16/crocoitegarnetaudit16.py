"""Personal sighting ablation. Report relay only as spectator evidence."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitegarnetrelay16 import FILE, development, sample
from crocoiteirispersonal16 import NAMES


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u = f["u"]
        y = f["y"]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        memory = f["memory"]
        masks = dict(
            all=u >= 0,
            memory=memory,
            prior=memory & ~f["seen"],
            relay=f["ally"] & ~memory & ~f["seen"],
            current=f["seen"],
        )
        print([(k, v.sum()) for k, v in masks.items()])
        plan = units(dict(r=ids), r, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pred.items()}
            score(rows, d, {"all": plan["all"]}, split, "overall", costs, NAMES, "current")
            score(
                rows,
                d,
                plan,
                split,
                "slice",
                {k: v[:, [0, 2, 3, 6]] for k, v in costs.items()},
                ["death", "late", "kill", "reply"],
                "current",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
