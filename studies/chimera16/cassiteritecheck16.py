"""Cassiterite. Marginalize five-second gains on every preplant clock.

Net and side use three-way Brier with neither as a class. Score net
before and after separating unresolved kills. Branch prices and direct
win are separate binary forecasts. Development, fixed-fit intervals.
"""

import numpy as np
import pandas as pd
from cassiteritepool16 import MAIN, TEST, path
from cerussitecheck16 import pooled as prev
from lazulitecheck16 import pooled as previous
from lazulitescore16 import OUT, SPLIT, brier, net, parts, read, record, setup


def pooled(b, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return f["pred"].astype(float) / 65535


def main():
    _, b, u, fr, use = setup()
    y = b["y"].astype(float)
    gap = net(b)
    first = parts(y[..., 0])[2]
    keep = parts(y[..., 3])[2]
    win = b["win_t"]

    def metrics(q, head=False):
        j = 2 if head else 0
        return dict(
            net=brier(q[..., j : j + 2] - gap),
            pair_side=brier(q[..., j + 4 : j + 6] - first),
            retain_side=brier(q[..., j + 8 : j + 10] - keep),
            win=(q[..., 17 if head else 15] - win) ** 2,
        )

    rows = []
    for s in SPLIT:
        q = pooled(b, s, "line")
        p = read(b, s, "team")
        neutral = parts(p[..., 3])[2] + parts(p[..., 6])[2][:, ::-1]
        tests = dict(
            road=metrics(prev(b, s, "road")),
            air=metrics(prev(b, s, "air")),
            previous=metrics(previous(b, s, "pool")),
            head=metrics(q, True),
            integrated_head=dict(win=(q[..., 16] - win) ** 2),
            clock=dict(
                net=brier(neutral - gap),
                pair_side=brier(parts(p[..., 0])[2] - first),
                retain_side=brier(parts(p[..., 3])[2] - keep),
            ),
        )
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            result = metrics(pooled(b, s, k), k == "direct")
            if k == "no_price":
                result.pop("win")
            tests[k] = result
        record(rows, s, fr, use, metrics(q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cassiteritecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='net' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
