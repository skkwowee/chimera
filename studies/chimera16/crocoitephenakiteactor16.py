"""Score actor-level forecasts with equal round weights."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitephenakiteroll16 import FILE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s = a["q"], a["s"]
        is_open = a["u"] == z["p"][s[q]]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, opener=is_open, others=~is_open))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: (a[k].astype(float) - a["y"]) ** 2 for k in a.files if k.startswith(key)}
            direct = costs.pop("direct")
            score(rows, d, groups, split, "actor", costs, NAMES, "full")
            score(
                rows,
                d,
                groups,
                split,
                "direct",
                dict(direct=direct[:, :2], full=costs["full"][:, :2]),
                NAMES[:2],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakiteactor.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
