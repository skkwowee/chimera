"""Jasmine. Test our first-damage factorization against the direct
one with matching supervision. Compare first and filtered clocks.
A common valuation of future casualty counts is included as a
secondary prediction, equally blended with Access. Development only.
"""

import numpy as np
import pandas as pd
from heatherscore16 import OUT, SPLITS, count_law, development, load
from jasminenet16 import path as direct
from jasminenet16 import shooter
from jasminepath16 import path
from jasminescore16 import analyze, duo, grade, read, truth


def main():
    z, _ = load()
    d = development()[0]
    tag = shooter(z)
    rows = []
    for s in SPLITS:
        i = np.flatnonzero(z["active"] & z["test"][s].any(0))
        u = duo(z, s, i)
        t = truth(z, tag, i)
        with np.load(OUT / f"heatherprice-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["idx"], i)
            price, access = f["surface"], f["access"]
        pool = {}
        for key in ("route", "side", "credit", "parallel"):
            _, p = read(z, s, key, path if key in ("route", "side") else direct)
            pool[key] = grade(z, i, t, p, u)
            value = (access + (price * count_law(p["dist"])).sum(1)) / 2
            pool[key]["blend"] = (value - d.win.to_numpy(float)[z["r"][i]]) ** 2
        tests = [("route", "side"), ("route", "credit"), ("credit", "parallel"), ("side", "credit")]
        analyze(d, z, i, s, u, pool, tests, rows)
    pd.DataFrame(rows).to_csv(OUT / "jasminestage.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
