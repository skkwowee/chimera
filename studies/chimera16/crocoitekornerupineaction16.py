"""Evaluate location forecasts alongside actual line and combat."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekornerupinehandoff16 import FILE, LANE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(LANE) as b:
        s = a["s"]
        q = a["q"]
        y = a["y"]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, new=~a["initial"], owner=a["initial"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: (a[k].astype(float) - y) ** 2 for k in a.files if k.startswith(key)}
            direct = costs.pop("direct")
            score(rows, d, groups, split, "paths", costs, NAMES, "full")
            score(
                rows,
                d,
                groups,
                split,
                "combat",
                dict(full=costs["full"][:, 11:], direct=direct[:, 11:]),
                NAMES[11:],
                "full",
            )
        print(y.sum(0))
        print("any handoff", y[:, 8].reshape(-1, 4).max(1).sum())
        for j in (4, 8, 16):
            prior = b["frozen"][:, 0]
            frozen = b["frozen"][:, j]
            actual = b["actual"][:, j]
            move = b["move"][:, j]
            swivel = b["swivel"][:, j]
            print(
                j,
                prior.sum(),
                frozen.sum(),
                actual.sum(),
                (actual & frozen).sum(),
                (frozen & ~prior).sum(),
                (frozen & ~prior & ~move).sum(),
                (frozen & ~prior & ~swivel).sum(),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupineaction.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
