"""Chrysoberyl. Two successive kill forecasts at a quiet landmark.

All reads remain eligible. A quiet first second forbids shots, deaths
and opposing damage through tick 63. Score ordered pairs with a null,
both role margins and the event indicator. Include a fixed-rate test
with Track's held forecast of two kills after a quiet second for all
models. Development only.
"""

import numpy as np
import pandas as pd
from cassiteritenext16 import path as prior
from chrysoberylscore16 import conditional
from chrysoberyltrack16 import MAIN, TEST, path, target
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def truth(b):
    y = target(b)
    first, second, trade, _, keep, live, back = np.moveaxis(y[..., 1:], -1, 0)
    late = 1 - y[..., 0]
    return np.stack(
        [first, second, second * late, trade, first * late, keep, live, back, back * late, trade * late], -1
    )


def main():
    _, b, u, fr, use = setup()
    y = truth(b)
    keys = (
        "first_pair",
        "second",
        "quiet",
        "trade",
        "opening_quiet",
        "retain",
        "survive",
        "answer",
        "answer_quiet",
        "trade_quiet",
    )
    rows = []
    for s in SPLIT:
        p = read(b, s, "track", path)

        def metrics(q, direct=False, p=p):
            a = q[..., 10:] if direct else q[..., :10]
            d = a - y[..., : a.shape[2]]
            out = {k: brier(d[..., j]) for j, k in enumerate(keys[: d.shape[-1]])}
            shooter, victim, side = parts(d[..., 2])
            fixed = conditional(a[..., 2], b) * p[..., 2].sum(1, keepdims=True)
            out.update(
                shooter=brier(shooter),
                victim=brier(victim),
                side=brier(side),
                event=d[..., 2].sum(1) ** 2,
                fixed=brier(fixed - y[..., 2]),
            )
            return out

        tests = dict(head=metrics(p, True))
        q = read(b, s, "chain", prior)
        tests["chain"] = {
            keys[i]: brier(q[..., j] - y[..., i]) for i, j in ((0, 0), (1, 1), (3, 2), (5, 7), (6, 8), (7, 4))
        }
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(read(b, s, k, path), k == "direct")
        record(rows, s, fr, use, metrics(p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylcompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='quiet' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
