"""Cerussite. Average two friendly eleven-way scores on the same clock.

Score friendly killer or victim on a retained first kill. Average
eleven-way errors across teams on all development decisions.
"""

import numpy as np
import pandas as pd
from cerussiteear16 import MAIN, TEST, path, target
from lazulitescore16 import OUT, SPLIT, brier, read, record, setup


def friendly(b, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return f["pred"].astype(float) / 65535


def role(q):
    a = q.reshape(-1, 2, 5, 5)
    return np.concatenate([a.sum(3), a.sum(2)[:, ::-1]], 2)


def main():
    z, b, u, frame, use = setup()
    y = target(b)

    def loss(p):
        return brier(p).mean(1)

    def metrics(p, k):
        if k == "observer":
            return dict(
                retain=loss(role(p[..., 3]) - y[..., 1]),
                late=loss(role(p[..., 4]) - y[..., 2]),
                quiet=loss(role(p[..., 5]) - y[..., 3]),
            )
        j = 40 if k == "direct" else 10
        d = p[..., j + 10 : j + 20] - y[..., 3]
        out = dict(
            quiet=loss(d),
            late=loss(p[..., j : j + 10] - y[..., 2]),
            shooter=loss(d[..., :5]),
            victim=loss(d[..., 5:]),
            side=loss(d.reshape(len(u), 2, 2, 5).sum(3)),
        )
        if j == 10:
            out.update(retain=loss(p[..., :10] - y[..., 1]), action=((p[..., 60] - y[..., 0, 4]) ** 2).mean(1))
        return out

    rows = []
    for s in SPLIT:
        p = friendly(b, s, "range")
        tests = dict(head=metrics(p, "direct"), observer=metrics(read(b, s, "team"), "observer"))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(friendly(b, s, k), k)
        record(rows, s, frame, use, metrics(p, "team"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cerussiteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='action' and ref=='straight'").to_string(index=False))


if __name__ == "__main__":
    main()
