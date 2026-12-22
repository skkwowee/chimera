"""Peridot. Compare the same joint network after longer training."""

import numpy as np
import pandas as pd
from peridotplus16 import MAIN, OUT, SPLITS, TEST, load, path
from peridotscore16 import intervals, read, scores, tasks, truth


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
        p = predict(z, s, "long")
        if s == "strict":
            np.testing.assert_array_equal(read(z, s, "broad"), p)
        m = tasks(p)
        for k in MAIN[1:] + ("chain",) + (TEST if s == "strict" else ()):
            q = read(z, s, k) if k == "chain" else predict(z, s, k)
            scores(z, "long", s, k, m, tasks(q), y, rows, stat)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "peridotsplit.csv", index=False, float_format="%.10f")
    print(out.query("scope=='quiet' and task=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
