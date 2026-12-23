"""Score integrated site and no-site winner models."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score
from crocoitecoralbench16 import loss
from crocoitecoraljoint16 import FILE, PRIOR, ROUTE, development, sample
from crocoitecoralprice16 import FILE as FEED
from crocoitejasperaudit16 import plan


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PRIOR) as bank, np.load(FEED) as earlier:
        for b in (a, bank, earlier):
            np.testing.assert_array_equal(f["s"], b["s"])
        y = f["y"][:, 4]
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = dict(zircon=loss(bank[key + "win"], y), feed=loss(earlier[key + "sortless"], y))
            for k in a.files:
                if k.startswith(key):
                    costs[k[len(key) :]] = loss(a[k], y)
            for ref in ("stillfull", "racefull"):
                score(rows, d, groups, split, "integrate", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecoralvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
