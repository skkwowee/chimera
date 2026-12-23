"""Post hoc switch to objective pricing after 85 elapsed seconds."""

import numpy as np
import pandas as pd
from crocoitejasperbench16 import OUT, loss, plan, score
from crocoitejasperprice16 import FILE, PRIOR, ROUTE, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PRIOR) as bank:
        for b in (a, bank):
            np.testing.assert_array_equal(f["s"], b["s"])
        groups = plan(z, f)
        late = f["age"] >= 85
        print(late.sum(), len(np.unique(z["r"][f["s"][late]])))
        y = f["y"][:, 4]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = bank[key + "win"]
            costs = dict(zircon=loss(base, y))
            for name in ("race", "still", "wrong", "base"):
                costs[name] = loss(np.where(late, a[key + name], base), y)
            for ref in ("zircon", "race"):
                score(rows, d, {"all": groups["all"]}, split, "switch", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitejaspergate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
