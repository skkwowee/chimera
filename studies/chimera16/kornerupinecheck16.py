"""Kornerupine. Seven-way Brier for the site and surviving numbers.

Compare the count table vs grouped classifier. Joint T-win marginal
compared to both the direct binary head and grouped forecast. First
decision by round and all distinct preplant clocks. Development only.
"""

import numpy as np
import pandas as pd
from kornerupinecount16 import OUT, TEST, path
from kornerupinescore16 import SPLIT, read, record, setup


def main():
    z, b, u, frame, use = setup()
    state = np.eye(7)[b["state"]]
    y = b["win_t"]

    def score(p, j=0):
        seven = p[:, j : j + 7]
        win = p[:, 14 + j : 21 + j].sum(1)

        def gap(v):
            return v[:, 2] + v[:, 5] - v[:, 0] - v[:, 3]

        return dict(
            state=((seven - state) ** 2).sum(1),
            plant=(seven[:, 6] - state[:, 6]) ** 2,
            gap=(gap(seven) - gap(state)) ** 2,
            win=(win - y) ** 2,
        )

    rows = []
    for s in SPLIT:
        q = read(u, s, "count", path)
        tests = dict(grouped=score(q, 7), binary=dict(win=(q[:, 28] - y) ** 2))
        for k in ("freeze", "separate") + (TEST if s == "strict" else ()):
            a = read(u, s, k, path)
            tests[k] = score(a, 7 if k == "direct" else 0)
        record(rows, s, frame, use, score(q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kornerupinecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='state' and ref=='grouped'").to_string(index=False))


if __name__ == "__main__":
    main()
