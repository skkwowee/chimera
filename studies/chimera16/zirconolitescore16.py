"""Zirconolite. Paired tests at the broad and exact pauses.

Primary strict Brier on quiet helper return damage for Joint versus
Own. Positive differences favor Joint. Report candidate and team
outcomes as secondary. Intervals condition on fitted models.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from selenitescore16 import OUT, compare, stats, tasks, truth
from zirconolitegear16 import MAIN, SPLITS, TEST, load, path
from zirconolitejoint16 import path as additional


def read(z, s, k):
    with np.load((additional if k in ("joint", "stack") else path)(s, k)) as f:
        for col in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[col], z[col])
        return tasks(f["pred"].astype(float)), expit(f["base"].astype(float))


def main():
    z = load()
    y = tasks(truth(z))
    stat = stats(z)
    rows = []
    for s in SPLITS:
        m, base = read(z, s, "joint")
        compare(rows, z, s, "joint", m, "material", dict(win=base), y, stat)
        for k in MAIN + ("stack",) + (TEST if s == "strict" else ()):
            q, b = read(z, s, k)
            np.testing.assert_array_equal(base, b)
            compare(rows, z, s, "joint", m, k, q, y, stat)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zirconolitescore.csv", index=False, float_format="%.10f")
    print(df.query("ref=='own' and scope=='quiet' and task=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
