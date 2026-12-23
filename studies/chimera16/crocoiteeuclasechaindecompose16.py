"""Exact round-weighted decomposition of squared team health error."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoiteeuclasechainjoint16 import FILE, GRID
from crocoiteeuclasechainmass16 import FILE as MASS
from crocoiteeuclasechainseed16 import FILE as SEED


def main():
    rows = []
    with np.load(FILE) as a, np.load(SEED) as b, np.load(GRID) as g, np.load(MASS) as m:
        t, u = g["t"], g["u"]
        q = g["q"][np.unique(t, return_index=True)[1]]
        hp = m["hp"][:, 0] / 100
        y = g["y"][:, 2]
        weight = 1 / np.bincount(q)[q]
        for split in ("strict", "teams", "maps"):
            for mode in ("base", "strong", "both"):
                k = split + "_" + mode
                v = (a[k] + b[k + "177"] + b[k + "3207"]) / 3
                e = np.zeros((len(q), 2, 5))
                e[t, u // 5, u % 5] = hp * (v[:, 0] - y)
                diagonal = (e**2).sum((1, 2))
                side = e.sum(2)
                within = (side**2).sum(1) - diagonal
                across = -2 * side[:, 0] * side[:, 1]
                total = (side[:, 0] - side[:, 1]) ** 2
                np.testing.assert_allclose(diagonal + within + across, total, atol=1e-10)
                row = dict(split=split, mode=mode)
                for name, x in dict(diagonal=diagonal, within=within, across=across, total=total).items():
                    row[name] = np.average(x, weights=weight)
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechaindecompose.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
