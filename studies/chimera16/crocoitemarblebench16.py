"""Destination and round costs relative to Coral with heading omitted."""

import numpy as np
import pandas as pd
from crocoitecoralscore16 import OUT, PLANT, cost, score, units
from crocoitemarbleprice16 import FILE
from crocoitemarblesite16 import FILE as SITE
from crocoitemarblesite16 import ROUTE, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PLANT) as b, np.load(SITE) as c:
        s = f["s"]
        for bank in (a, b, c):
            np.testing.assert_array_equal(s, bank["s"])
        y = c["site"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        groups = units(dict(r=ids), r, dict(all=s >= 0, first=f["first"], late=f["age"] >= 85))
        cond = units(dict(r=ids), r, dict(plant=y < 2, distant=(y < 2) & (f["wait"] > 1024)))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            qs = {k[len(key) :]: c[k] for k in c.files if k.startswith(key)}
            p = b[key + "stillplant"]
            joint = {k: cost(p, q, y)[:, None] for k, q in qs.items()}
            choice = {k: np.c_[(q - (y == 1)) ** 2, ((q > 0.5) != (y == 1))] for k, q in qs.items()}
            score(rows, d, groups, split, "joint", joint, ["eventual"], "face")
            score(rows, d, cond, split, "choice", choice, ["brier", "error"], "face")
            plants = {}
            wins = {}
            for k in a.files:
                if not k.startswith(key):
                    continue
                if k.endswith("plant"):
                    plants[k[len(key) :]] = (a[k] - f["y"][:, 3])[:, None] ** 2
                else:
                    wins[k[len(key) :]] = (a[k] - f["y"][:, 4])[:, None] ** 2
            score(rows, d, groups, split, "win", wins, ["win"], "face")
            score(rows, d, groups, split, "plant", plants, ["plant"], "faceplant")
    pd.DataFrame(rows).to_csv(OUT / "crocoitemarblebench.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
