"""Conditional accuracy on held C4, including the nearest route rule."""

import numpy as np
import pandas as pd
from crocoitecoralscore16 import CUE, FILE, OUT, ROUTE, development, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(CUE) as c:
        s = f["s"]
        for v in (a, c):
            np.testing.assert_array_equal(s, v["s"])
        y = a["site"]
        held, active, zone = f["held"].transpose(2, 0, 1)
        live = held.any(1)
        early = live & ~(held & zone).any(1) & ~active.any(1)
        dist = f["dist"][np.arange(len(s)), 10 + held.argmax(1), :, 0]
        nearest = dist.argmin(1)
        ids, r = np.unique(z["r"][s], return_inverse=True)

        def first(mask):
            ix = np.flatnonzero(mask)
            ix = ix[z["t"][s[ix]].argsort(kind="stable")]
            out = np.zeros_like(mask)
            out[ix[np.unique(r[ix], return_index=True)[1]]] = True
            return out

        groups = units(
            dict(r=ids),
            r,
            dict(
                held=live & (y != 2),
                early=early & (y != 2),
                first=first(early) & (y != 2),
                long=early & (y != 2) & (f["wait"] > 1024),
            ),
        )
        for split in ("strict", "teams", "maps"):
            models = {k: a[split + "_" + k] > 0.5 for k in ("solo", "attack", "still", "full", "wrong", "team")}
            models.update(visual=c[split + "_visual"] > 0.5, nearest=nearest)
            costs = {k: (y != v).astype(float)[:, None] for k, v in models.items()}
            score(rows, d, groups, split, "conditional", costs, ["error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitecoralnear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
