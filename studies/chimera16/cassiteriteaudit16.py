"""Cassiterite. Friendly role errors across teams on every pause.

Score first and second 11-way forecasts independently for each team,
then average. An absent or ambiguous second kill has no participant.
Inputs are shared friendly telemetry and potential cue proxies, without
an enemy identifier. Compare a separate observer who sees both sides.
Primary strict first second-role vs separately trained direct.
"""

import numpy as np
import pandas as pd
from cassiteriteear16 import MAIN, TEST, path, roles, target
from cassiteritenext16 import path as observer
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
        j = 20 if k == "direct" else 0
        a = p[..., j : j + 10] - y[..., 0]
        d = p[..., j + 10 : j + 20] - y[..., 1]
        return dict(
            first_pair=loss(a),
            second=loss(d),
            shooter=loss(d[..., :5]),
            victim=loss(d[..., 5:]),
            side=loss(d.reshape(*d.shape[:2], 2, 5).sum(3)),
            event=(d.sum(2) ** 2).mean(1),
        )

    rows = []
    for s in SPLIT:
        p = friendly(b, s, "range")
        q = read(b, s, "chain", observer)
        tests = dict(
            head=metrics(p, "direct"),
            observer=metrics(np.concatenate([roles(q[..., i]) for i in (0, 1)], -1), "observer"),
        )
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(friendly(b, s, k), k)
        record(rows, s, frame, use, metrics(p, "range"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cassiteriteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='second' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
