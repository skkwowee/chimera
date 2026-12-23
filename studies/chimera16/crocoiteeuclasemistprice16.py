"""Test whether survival changes carry through to casualty counts and round wins."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistscore16 import canonical, losses, score, units
from crocoiteeuclasemisttilt16 import DATA, FILE, GALE, OUT, SPLITS, load


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    rows = []
    grid = np.indices((6, 6)).reshape(2, -1).T
    both = grid.min(1) > 0
    lead = grid[:, 1] - grid[:, 0]
    y = b["y"].any(2)
    obs = y.reshape(-1, 2, 5).sum(2) @ np.array([6, 1])
    with np.load(FILE) as f, np.load(DATA) as a, np.load(GALE) as g:
        q, p = a["q"], a["p"]
        aimed = np.bincount(q, weights=a["view"][:, 0] >= 0.25) > 0
        plan = units(dict(r=ids), r, dict(all=r >= 0, canonical=clean, aimed=aimed))
        for split in SPLITS:
            k = split + "_"
            values = {}
            for name in f:
                if not name.startswith(k) or not name.endswith("_counts"):
                    continue
                prefix = name[:-6]
                pmf = f[name]
                risk = f[prefix + "risk"]
                win = f[prefix + "win"]
                if prefix == k + "gale_":
                    np.testing.assert_allclose(win, g[k + "spread_scaled"], atol=1e-6)
                err = np.bincount(q, weights=(y[q, p].astype(float) - risk) ** 2) / np.bincount(q)
                values[prefix[len(k) : -1]] = np.c_[
                    losses(b["win"], win),
                    err,
                    ((pmf - np.eye(36)[obs]) ** 2).sum(1),
                    (pmf @ both - both[obs]) ** 2,
                    (pmf @ lead - lead[obs]) ** 2,
                ]
            score(rows, d, plan, split, "tilt", values, ["win", "log", "death", "count", "both", "net"], "gale")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemistprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
