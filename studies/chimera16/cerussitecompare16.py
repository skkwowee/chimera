"""Cerussite. Evaluate action, hit and kill timing jointly.

Score first kill, retained, one-second quiet and two-second quiet retained
pairs on every development pause. Brier sums include null. Also collapse
the long-warning pair scores to either player, side and any occurrence.
"""

import numpy as np
import pandas as pd
from cerussitenet16 import path as prior
from cerussitephase16 import MAIN, TEST, flow, path
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def outcomes(b):
    y = b["y"]
    return np.concatenate([y[..., [0, 3, 5]], y[..., 3:4] & (b["action"] >= 128)[:, None, None]], -1)


def main():
    _, b, u, fr, use = setup()
    f = flow(b)
    y = outcomes(b)
    onset = f["bucket"][:, None] == np.arange(4)

    def metrics(p, k):
        cut = 5 if k == "direct" else 0
        d = p[..., cut : cut + 4] - y
        pair = d[..., 3]
        s, v, t = parts(pair)
        out = dict(
            first_pair=brier(d[..., 0]),
            retain=brier(d[..., 1]),
            quiet=brier(d[..., 2]),
            deep=brier(pair),
            shooter=brier(s),
            victim=brier(v),
            side=brier(t),
            event=pair.sum(1) ** 2,
        )
        if cut == 0:
            out.update(hit=brier(p[..., 4] - f["hit"]), onset=brier(p[..., 9:13].max(1) - onset))
        return out

    rows = []
    for s in SPLIT:
        p = read(b, s, "road", path)
        tests = dict(head=metrics(p, "direct"))
        q = read(b, s, "road", prior)
        tests["gate"] = dict(
            quiet=brier(q[..., 0] - y[..., 2]),
            retain=brier(q[..., 1] - y[..., 1]),
            first_pair=brier(q[..., 2] - y[..., 0]),
        )
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(read(b, s, k, path), k)
        record(rows, s, fr, use, metrics(p, "road"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cerussitecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='deep' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
