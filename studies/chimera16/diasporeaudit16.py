"""Diaspore. Friendly role errors across teams on every pause.

Score immediate and delayed fatal hit roles, with none as the last
class. Primary strict first lethal role vs empty. Development only.
"""

import numpy as np
import pandas as pd
from diasporeear16 import MAIN, TEST, path, roles, target
from diasporehit16 import path as observer
from lazulitescore16 import OUT, SPLIT, brier, read, record, setup


def friendly(b, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return f["pred"].astype(float) / 65535


def main():
    _, b, _, frame, use = setup()
    y = target(b)

    def loss(p):
        return brier(p).mean(1)

    def metrics(p, k):
        if k == "observer":
            d = p[..., :10] - y[..., 1]
            late = p[..., 10:20] - y[..., 2]
        else:
            j = 30 if k == "direct" else 10
            d = p[..., j : j + 10] - y[..., 1]
            late = p[..., j + 10 : j + 20] - y[..., 2]
        out = dict(
            instant=loss(d),
            later=loss(late),
            shooter=loss(d[..., :5]),
            victim=loss(d[..., 5:]),
            side=loss(d.reshape(*d.shape[:2], 2, 5).sum(3)),
            event=(d.sum(2) ** 2).mean(1),
        )
        if k not in ("direct", "observer"):
            out["hit"] = loss(p[..., :10] - y[..., 0])
        return out

    rows = []
    for s in SPLIT:
        p = friendly(b, s, "kit")
        q = read(b, s, "kit", observer)
        tests = dict(
            head=metrics(p, "direct"),
            observer=metrics(np.concatenate([roles(q[..., i]) for i in (1, 2)], -1), "observer"),
        )
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(friendly(b, s, k), k)
        record(rows, s, frame, use, metrics(p, "kit"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diasporeaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='instant' and ref=='empty'").to_string(index=False))


if __name__ == "__main__":
    main()
