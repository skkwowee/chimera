"""Paired repeat and movement-only supervision controls."""

import numpy as np
import pandas as pd
from crocoitemarblefocus16 import FILE, development, sample
from crocoitemarblescore16 import NAMES, OUT, plans, score


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        groups = plans(z, a)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {
                k[len(key) :]: (a[k][:, :4].astype(float) - a["y"][:, :4]) ** 2 for k in a.files if k.startswith(key)
            }
            score(rows, d, groups, split, "movement", costs, NAMES[:4], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitemarblerep.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
