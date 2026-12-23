"""Score demo objective and terminal outcomes on the same +32 boards."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitejasperrace16 import FILE, ROUTE, development, sample


def plan(z, f):
    s = f["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    has = f["held"][:, :, 0].any(1)
    return units(
        dict(r=ids), r, dict(all=s >= 0, held=has, release=f["drop"][:, 0] > 0, late=f["age"] >= 85, first=f["first"])
    )


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f:
        np.testing.assert_array_equal(f["s"], a["s"])
        y = a["y"]
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {}
            for k in a.files:
                if not k.startswith(key):
                    continue
                p = a[k].astype(float)
                end = p[:, 5:] / p[:, 5:].sum(1, keepdims=True)
                costs[k[len(key) :]] = np.c_[
                    (p[:, :5] - y[:, :5]) ** 2, ((end - y[:, 5:]) ** 2).sum(1), (end[:, 1] + end[:, 3] - y[:, 4]) ** 2
                ]
            score(
                rows,
                d,
                groups,
                split,
                "objective",
                costs,
                ["four", "eight", "sixteen", "plant", "win", "end", "sumwin"],
                "race",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitejasperaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
