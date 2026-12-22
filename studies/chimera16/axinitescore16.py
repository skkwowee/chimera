"""Axinite. Incremental benefit of buffered gun reports.

Keep immediate observations of each candidate, friendly wound telemetry
and the restricted public encoder fixed. Primary quiet hit Brier at
+38 vs Personal. All other outcomes and comparisons exploratory.
Independent per-person predictions can exceed one when summed.
"""

import numpy as np
import pandas as pd
from axinitegear16 import MAIN, SPLITS, TEST, load, path
from scipy.special import expit
from selenitescore16 import OUT, compare, stats, tasks, truth


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[col], z[col])
        return tasks(f["pred"].astype(float)), expit(f["base"].astype(float))


def main():
    z = load()
    y = tasks(truth(z))
    stat = stats(z)
    rows = []
    for s in SPLITS:
        m, base = read(z, s, "buffer")
        compare(rows, z, s, "buffer", m, "material", dict(win=base), y, stat)
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            q, b = read(z, s, k)
            np.testing.assert_array_equal(base, b)
            compare(rows, z, s, "buffer", m, k, q, y, stat)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axinitescore.csv", index=False, float_format="%.10f")
    print(df.query("ref=='personal' and scope=='quiet' and task=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
