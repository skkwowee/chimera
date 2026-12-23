"""Does the effect survive one clock per opening and multi-player contact?
Components use projected access only, with same-clock activity masks."""

import numpy as np
import pandas as pd
from crocoiteeuclasestridecompare16 import (
    FILE,
    NET,
    OLD,
    OUT,
    RESIDUAL,
    SPLITS,
    development,
    forecasts,
    sample,
    score,
    units,
)
from crocoiteeuclasestridescore16 import measures, pack


def main():
    rows = []
    d = development()[0]
    z = sample()
    with np.load(FILE) as a, np.load(NET) as f, np.load(RESIDUAL) as r, np.load(OLD) as c:
        q, j = a["q"], a["j"]
        size = a["size"].max(1)
        plan = units(
            dict(r=z["r"][a["s"]]),
            q,
            dict(first=j == 0, second=j == 1, third=j == 2, alone=size == 1, duel=size == 2, multi=size > 2),
        )
        for split in SPLITS:
            key = split + "_"
            pp = forecasts(f, c, r, key)
            costs = {}
            for mode in ("base", "swing", "double", "individual"):
                v = pack(a, pp[mode][:, 0])
                costs[mode] = measures(a["actual"], v, a["project"], a[key + "combat"], a["win"])[:, [0, 2, 4, 7]]
            score(rows, d, plan, split, "component", costs, ["swing", "actor", "opposing", "win"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestridecomponent.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
