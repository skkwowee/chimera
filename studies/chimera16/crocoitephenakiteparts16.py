"""Score actor-level forecasts with equal round weights."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitephenakitecue16 import FILE as CUE
from crocoitephenakiteroll16 import FILE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(CUE) as c:
        for name in ("q", "j", "s", "u", "y"):
            np.testing.assert_array_equal(a[name], c[name])
        q, s = a["q"], a["s"]
        is_open = a["u"] == z["p"][s[q]]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, opener=is_open, others=~is_open))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: (a[k].astype(float) - a["y"]) ** 2 for k in a.files if k.startswith(key)}
            costs = {
                "full": costs["full"],
                **{k[len(key) :]: (c[k].astype(float) - a["y"]) ** 2 for k in c.files if k.startswith(key)},
            }
            score(rows, d, groups, split, "actor", costs, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakiteparts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
