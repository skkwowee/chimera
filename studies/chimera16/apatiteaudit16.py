"""Apatite. Average two friendly eleven-way scores on the same clock.

Score friendly killer, friendly victim or no first kill. A distinct
five-slot target represents the teammate returning the kill on the
victim's side. Direct heads have no return forecast for comparison.
Spectator has hidden inputs and uses the same labels. Development.
"""

import numpy as np
import pandas as pd
from apatiteear16 import MAIN, TEST, path, target
from apatitescore16 import OUT, SPLIT, brier, read, record, setup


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
            pred = role(p[..., 0])
            safe = role(p[..., 4])
        else:
            j = 30 if k == "direct" else 0
            pred = p[..., j : j + 10]
            safe = p[..., 40:50] if j else p[..., 20:30]
        d = pred - y[..., 4]
        out = dict(
            role=loss(d),
            shooter=loss(d[..., :5]),
            victim=loss(d[..., 5:]),
            late_safe=loss(safe - y[..., 5]),
            side=loss(d.reshape(len(u), 2, 2, 5).sum(3)),
        )
        if k not in ("observer", "direct"):
            out.update(trade=loss(p[..., 10:20] - y[..., 3]), response=loss(p[..., 50:] - y[..., :5, 6]))
        return out

    rows = []
    for s in SPLIT:
        p = friendly(b, s, "team")
        tests = dict(head=metrics(p, "direct"), observer=metrics(read(b, s, "cross"), "observer"))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(friendly(b, s, k), k)
        record(rows, s, frame, use, metrics(p, "team"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apatiteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='role' and ref=='wrong'").to_string(index=False))


if __name__ == "__main__":
    main()
