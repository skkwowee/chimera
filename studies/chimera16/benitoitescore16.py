"""Benitoite. Score both directions of the first HP exchange.

Score summed Brier across 20 possible first shots that land, with a
null class for the complement of each task. 'side' scores only which
side secures the kill and survives. Contrast is squared error on the
signed outcome (+1 for the pair, −1 for their rival, 0 otherwise).
Held development forecasts and paired series bootstrap.
"""

import numpy as np
import pandas as pd
from anatasescore16 import OUT, SPLIT, brier, data, masks, read, record
from benitoitebank16 import RESULT, TASK
from benitoitenet16 import TEST, path


def saved():
    z = data()
    with np.load(RESULT) as f:
        for k in ("tick", "r"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def scores(z, q, direct=False):
    n = len(q)
    p = q[..., 6:] if direct else q[..., :6]
    y = z["y"].astype(float)
    out = brier(p.reshape(n, 20, 6), y.reshape(n, 20, 6))
    ans = {k: out[:, j] for j, k in enumerate(TASK)}
    clean = p[..., 2]
    truth = y[..., 2]
    side = clean.sum((1, 2))
    actual = truth.sum((1, 2))
    ans.update(
        side=brier(side, actual),
        contrast=((side - actual) @ np.array([1, -1])) ** 2,
        outgoing=brier(clean[..., 0].reshape(n, 10), truth[..., 0].reshape(n, 10)),
        incoming=brier(clean[..., 1].reshape(n, 10), truth[..., 1].reshape(n, 10)),
        actor=brier(clean.sum((2, 3)), truth.sum((2, 3))),
        rival=brier(clean.sum((1, 3)), truth.sum((1, 3))),
        exchange=(p[..., 0].sum((1, 2, 3)) - y[..., 0].sum((1, 2, 3))) ** 2,
    )
    return ans


def main():
    z = saved()
    rows = []
    small = {k: v for k, v in masks(z).items() if k in ("all", "first")}
    for s in SPLIT:
        for k in ("forward", "fan"):
            a = read(z, s, k, path)
            q = scores(z, a)
            record(rows, z, s, k, "head", q, scores(z, a, True), small)
            if k == "forward":
                base = q
            else:
                record(rows, z, s, k, "forward", q, base, small)
        if s == "strict":
            for k in TEST:
                a = read(z, s, k, path)
                ref = scores(z, a, k == "direct")
                record(rows, z, s, "forward", k, base, ref, masks(z) if k in ("still", "silent", "wrong") else small)
                if k == "chain":
                    chain = ref
                if k == "direct":
                    record(rows, z, s, "chain", k, chain, ref, small)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benitoitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean' and model=='forward' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
