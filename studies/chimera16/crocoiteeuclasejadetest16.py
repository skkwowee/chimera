"""Score two-stage death-weighted player-value models against Agate."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import GROUP
from crocoiteeuclasejadebridge16 import FILE, OUT, SPLITS, load, m, terms
from crocoiteeuclasejadeeval16 import MASK, PRED, losses, score
from crocoiteeuclasejadescale16 import shift


def main():
    b, z, d, plan = load()
    rows = []
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    c = terms(size[:, None], np.minimum(grid[None], size[:, None]), b["state"][:, 0, None], "count")
    with np.load(PRED) as f, np.load(FILE) as a, np.load(MASK) as g:
        n, mask = g["n"], g["m"]
        for split in SPLITS:
            k = split + "_"
            pmf = np.bincount(n * 36 + GROUP[mask], weights=g[k + "instant"], minlength=len(size) * 36).reshape(-1, 36)
            np.testing.assert_allclose(pmf.sum(1), 1, atol=1e-8)
            base = f[k + "base"]
            agate = f[k + "agate"]
            best = shift(base, agate, base, 4)
            vals = dict(base=base, agate=agate, scaled=best, bare=f[k + "bare"])
            death = {}
            for name in a.files:
                if not name.startswith(k):
                    continue
                v = a[name]
                short = name[len(k) :]
                if short.startswith("risk"):
                    death[short] = ((v - b["y"].any(2)) ** 2).sum(1, keepdims=True)
                elif short.startswith("direct"):
                    vals[short] = m.expit(v[:, 0])
                else:
                    p = m.expit(v[:, :1] + np.einsum("ijk,ik->ij", c, v[:, 1:]))
                    vals[short] = (pmf * p).sum(1)
                    vals["plus_" + short] = shift(vals[short], agate, base, 4)
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            for ref in ("base", "scaled", "bare", "price_full"):
                score(rows, d, {"all": plan["all"]}, split, "bridge", costs, ["win", "log"], ref)
            score(rows, d, {"all": plan["all"]}, split, "bridge", death, ["dead"], "risk_full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
