"""Compare direct, path, terminal-mixture and fixed Zircon prices."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score
from crocoitejasperaudit16 import plan
from crocoitejasperprice16 import FILE, PRIOR, ROUTE, development, sample


def loss(p, y):
    return np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))]


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PRIOR) as bank:
        for b in (a, bank):
            np.testing.assert_array_equal(f["s"], b["s"])
        y = f["y"]
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            plant = {}
            costs = dict(zircon=loss(bank[key + "win"], y[:, 4]))
            for k in a.files:
                if not k.startswith(key):
                    continue
                if k.endswith("plant"):
                    plant[k[len(key) :]] = loss(a[k], y[:, 3])
                else:
                    costs[k[len(key) :]] = loss(a[k], y[:, 4])
            for ref in ("base", "zircon"):
                score(rows, d, groups, split, "price", costs, ["win", "log"], ref)
            score(rows, d, groups, split, "plant", plant, ["plant", "log"], "baseplant")
    pd.DataFrame(rows).to_csv(OUT / "crocoitejasperbench.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
