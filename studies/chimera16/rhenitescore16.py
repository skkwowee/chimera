"""Rhenite. Score post-wound actor risks and surviving trade assignment.

Score individual binary events even if the model fits competing risks.
Owner is first quiet reply only. Rows for the wounded teammate can
never be trades. Hold the candidate set constant across competitors.
"""

import numpy as np
import pandas as pd
from peridotscore16 import intervals, scores
from peridotscore16 import tasks as prior
from peridotsplit16 import predict as previous
from rhenitegear16 import MAIN, OUT, SPLITS, TEST, labels, load, path

NAMES = ("fire", "early", "given", "hit", "safe", "loss", "finish", "secured", "trade", "owner")


def truth(z):
    change = 1 + np.sign(z["them"] - z["us"])
    return np.c_[labels(z).reshape(len(change), 50), z["win"], np.eye(3)[change]]


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[col], z[col])
        return f["pred"].astype(float)


def tasks(p):
    return dict(
        zip(NAMES, p[:, :50].reshape(-1, 5, 10).transpose(2, 0, 1), strict=True), win=p[:, 50], change=p[:, 51:]
    )


def benchmark(z, s):
    a = prior(previous(z, s, "long"))
    a["trade"] = a["trade"] * (np.arange(5)[None] != z["v"][:, None] % 5)
    return a


def main():
    z = load()
    y = tasks(truth(z))
    stat = intervals(z)
    rows = []
    for s in SPLITS:
        m = tasks(read(z, s, "coupled"))
        scores(z, "coupled", s, "peridot", m, benchmark(z, s), y, rows, stat)
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            p = tasks(read(z, s, k))
            if k == "single":
                p = {j: p[j] for j in NAMES[6:]}
            scores(z, "coupled", s, k, m, p, y, rows, stat)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rhenitescore.csv", index=False, float_format="%.9f")
    print(out.query("split=='strict' and task=='trade' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
