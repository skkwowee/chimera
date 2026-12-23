"""Compare access to each fixed point, by initial support."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteonyxnet16 import FILE, NAMES, development, sample


def plans(z, a):
    s = a["s"]
    return units(
        dict(r=z["r"][s]),
        a["q"],
        dict(all=a["q"] >= 0, defense=a["w"] >= 5, alone=~a["backup"], help=a["backup"], contested=a["enemy"]),
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        groups = plans(z, a)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: (a[k].astype(float) - a["y"]) ** 2 for k in a.files if k.startswith(key)}
            score(rows, d, groups, split, "lane", costs, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
