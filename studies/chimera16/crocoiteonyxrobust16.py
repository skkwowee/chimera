"""Sensitivity to field of view and eligibility. Hold predictions fixed.
Observed survival and later coverage define scoring slices only."""

import numpy as np
import pandas as pd
from crocoiteonyxfollow16 import FILE, GRID, OWNER, RAY, development, sample
from crocoiteonyxrank16 import OUT, best, score, simple, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b, np.load(RAY) as r, np.load(GRID) as g:
        i = a["i"]
        u = a["u"]
        q, w = a["q"], a["w"]
        frame = dict(r=z["r"][a["s"]])
        control = simple(z, a, b, r)
        for deg in (30, 45, 60):
            ok = r["line"][q, :, w] & (r["angle"][q, :, w] >= np.cos(np.deg2rad(deg))) & ~r["blind"][q, :, w]
            ix = np.arange(len(q))
            initial = ok[ix, 0, w]
            for j, k in ((1, 1), (3, 8)):
                owner = ok[ix, j, w]
                truth = ok[i, j, u] & ~owner[i]
                if deg == 45:
                    np.testing.assert_array_equal(truth, a["y"][:, k])
                actual = initial & (np.bincount(i, weights=truth) > 0)
                survive = g["survive"][q, j - 1, w]
                groups = units(frame, q, dict(all=actual, live=actual & survive, shift=actual & g["move"][q, j - 1, w]))
                for split in ("strict", "teams", "maps"):
                    ranks = {key: control[key] for key in ("nearest", "aim")}
                    ranks["full"] = a[split + "_full"][:, k]
                    cost = {key: (~truth[best(p, i)]).astype(float)[:, None] for key, p in ranks.items()}
                    score(rows, d, groups, split, "angle" + str(deg), cost, ["short" if j == 1 else "long"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxrobust.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
