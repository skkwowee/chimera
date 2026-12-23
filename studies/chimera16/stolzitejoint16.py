"""Stolzite. Compare marginal death risk with explicit branching.
Outcome is death without a completed plant in the two-second window.
The marginal baseline includes deaths after a completed plant.
"""

import numpy as np
import pandas as pd
from stolzitebranch16 import FILE, OLD, SETS
from stolzitescore16 import cohort, development, g, load, m, read, report


def main():
    report(FILE, "stolzitejoint", [(k, "full") for k in ("base", "wrong", "flat")])
    z, _, arms = read(FILE)
    d = development()[0]
    w = load(z)
    ix, y, b, panels, h = cohort(z, w, d)
    meta = d.iloc[b["r"]].reset_index(drop=True)
    rows = []
    with np.load(OLD) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            old = (f[split][ix, :32] @ SETS)[np.arange(len(ix)), h]
            new = arms[split + "_full"][:, 0]
            for scope, i in panels.items():
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    "roster_vs_full",
                    ["loss"],
                    ((old - y[:, 0]) ** 2)[i, None],
                    ((new - y[:, 0]) ** 2)[i, None],
                )
    path = m.OUT / "stolzitejoint.csv"
    pd.DataFrame(rows).to_csv(path, index=False, header=False, mode="a", float_format="%.10f")


if __name__ == "__main__":
    main()
