"""Zirconolite. Compare personal and shared late sound updates.

Contrast the fully shared series of reports against sharing only
at the injury. Compare matched wrong directions and latency.
Whole-series paired intervals, development only.
"""

import numpy as np
import pandas as pd
from zirconolitescore16 import OUT, compare, read, stats, tasks, truth
from zirconolitetime16 import MAIN, SPLITS, TEST, load, path


def forecast(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[col], z[col])
        return tasks(f["pred"].astype(float))


def main():
    z = load()
    y = tasks(truth(z))
    stat = stats(z)
    rows = []
    for s in SPLITS:
        m = forecast(z, s, "track")
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            compare(rows, z, s, "track", m, k, forecast(z, s, k), y, stat)
        for k in ("joint", "update", "own", "vanilla"):
            compare(rows, z, s, "track", m, k, read(z, s, k)[0], y, stat)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zirconolitetiming.csv", index=False, float_format="%.10f")
    print(df.query("scope=='quiet' and task=='hit' and ref=='alone'").to_string(index=False))


if __name__ == "__main__":
    main()
