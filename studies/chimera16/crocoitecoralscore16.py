"""Evaluate joint destination and plant probabilities on every eligible board."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitecoralchoice16 import FILE, ROUTE, development, sample
from crocoitecoralcue16 import FILE as CUE
from crocoitejasperprice16 import FILE as PLANT
from crocoitejasperrace16 import FILE as SPEED


def forecasts(a, b, c, key):
    return b[key + "stillplant"], c[key + "still"][:, 2], {k[len(key) :]: a[k] for k in a.files if k.startswith(key)}


def cost(p, q, y):
    prob = np.c_[p * (1 - q), p * q, 1 - p]
    return ((prob - np.eye(3)[y]) ** 2).sum(1)


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PLANT) as b, np.load(SPEED) as c, np.load(CUE) as cue:
        s = f["s"]
        for file in (a, b, c, cue):
            np.testing.assert_array_equal(s, file["s"])
        y = a["site"]
        soon = np.where(f["y"][:, 2], y, 2)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        groups = units(dict(r=ids), r, dict(all=s >= 0, first=f["first"], late=f["age"] >= 85))
        cond = units(dict(r=ids), r, dict(plant=y < 2, distant=(y < 2) & (f["wait"] > 1024), soon=soon < 2))
        for split in ("strict", "teams", "maps"):
            p, t, qs = forecasts(a, b, c, split + "_")
            np.testing.assert_array_equal(cue[split + "_full"], qs["full"])
            extra = forecasts(cue, b, c, split + "_")[2]
            assert set(qs) & set(extra) == {"full"}
            qs.update(extra)
            joint = {k: np.c_[cost(p, q, y), cost(t, q, soon)] for k, q in qs.items()}
            choice = {k: np.c_[(q - (y == 1)) ** 2, ((q > 0.5) != (y == 1))] for k, q in qs.items()}
            score(rows, d, groups, split, "joint", joint, ["eventual", "sixteen"], "full")
            score(rows, d, cond, split, "choice", choice, ["brier", "error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitecoralscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
