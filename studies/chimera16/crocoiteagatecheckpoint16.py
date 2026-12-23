"""Round-weighted costs for online corrections versus the frozen forecast."""

import numpy as np
import pandas as pd
from crocoiteagatestream16 import FILE, ROUTE, development, sample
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
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=s >= 0, first=f["first"], fresh=a["n"] == 0, short=(a["n"] >= 1) & (a["n"] <= 4), long=a["n"] >= 5
            ),
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: loss(a[k], y) for k in a.files if k.startswith(key)}
            score(rows, d, plan, split, "online", costs, ["win", "log"], "blend")
            score(rows, d, dict(all=plan["all"]), split, "online", costs, ["win", "log"], "feed")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagatecheckpoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
