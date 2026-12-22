"""Rhenite. Score augmentation on the identical +38 sample.

Broad never sees a quiet assignment label. Omit its owner prediction.
"""

import numpy as np
import pandas as pd
from rheniteplus16 import MAIN, OUT, SPLITS, TEST, path
from rhenitescore16 import benchmark, intervals, load, read, scores, tasks, truth


def predict(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[col], z[col])
        return f["pred"].astype(float)


def main():
    z = load()
    y = tasks(truth(z))
    stat = intervals(z)
    rows = []
    for s in SPLITS:
        m = tasks(predict(z, s, "together"))
        scores(z, "together", s, "peridot", m, benchmark(z, s), y, rows, stat)
        scores(z, "together", s, "coupled", m, tasks(read(z, s, "coupled")), y, rows, stat)
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            p = tasks(predict(z, s, k))
            if k == "broad":
                del p["owner"]
            scores(z, "together", s, k, m, p, y, rows, stat)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rhenitesplit.csv", index=False, float_format="%.9f")
    print(out.query("split=='strict' and task=='trade' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
