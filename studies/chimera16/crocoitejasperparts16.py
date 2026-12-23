"""Paired series comparisons for objective controls and shrinkage."""

import numpy as np
import pandas as pd
from crocoitejasperaudit16 import plan
from crocoitejasperbench16 import OUT, loss, score
from crocoitejasperlane16 import FILE, PRIOR, ROUTE, development, sample
from crocoitejasperprice16 import FILE as PRICE


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PRIOR) as bank, np.load(PRICE) as fixed:
        for b in (a, bank, fixed):
            np.testing.assert_array_equal(f["s"], b["s"])
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            models = {k[len(key) :]: a[k] for k in a.files if k.startswith(key)}
            models["zircon"] = bank[key + "win"]
            for name in ("base", "still", "race"):
                models[name] = fixed[key + name]
            np.testing.assert_allclose(models["full"], models["still"], atol=1e-6)
            costs = {k: loss(v, f["y"][:, 4]) for k, v in models.items()}
            for ref in ("full",):
                score(rows, d, groups, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitejasperparts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
