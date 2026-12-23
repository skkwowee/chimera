"""Round-weighted costs for online corrections versus the frozen forecast."""

import numpy as np
import pandas as pd
from crocoiteagateform16 import FILE, ROUTE, development, sample
from crocoitebondscore16 import OUT, score, units
from crocoitecoralbench16 import loss


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f:
        s = f["s"]
        np.testing.assert_array_equal(s, a["s"])
        y = f["y"][:, 4]
        rd = d.iloc[z["r"][s]]["round"].to_numpy()
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, first=f["first"], early=rd <= 12, late=rd > 12, small=f["live"].sum(1) <= 5),
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: loss(a[k], y) for k in a.files if k.startswith(key)}
            score(rows, d, plan, split, "online", costs, ["win", "log"], "base")
            score(rows, d, dict(all=plan["all"]), split, "online", costs, ["win", "log"], "blend")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagatevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
