"""Sinhalite. Paired development Brier across the ten roster slots.

Individual probabilities need not add to one. Sum squared errors per
pause, all players, zeros for the ineligible. Kill is a gun return on
the shooter in the next 1.5s regardless of helper survival. Safe means
dealing gun HP to the shooter before taking gun HP from that shooter
and living through +3s or round end. First preplant read primary.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks
from gapfresh16 import rotate
from iolitenet16 import data
from kornerupinescore16 import record
from sinhalitebank16 import FILE, TASK
from sinhalitenet16 import OUT, SPLIT, TEST, add, path


def read(u, s, k, fn=path):
    with np.load(fn(s, k)) as f:
        np.testing.assert_array_equal(f["u"], u)
        return f["pred"].astype(float)


def setup():
    z = add(data())
    with np.load(FILE) as f:
        b = dict(f)
    u = b["u"]
    use = dict(all=np.ones(len(u), bool), first=masks(z)["first"][u])
    assert use["first"].sum() == 1777
    return z, b, u, z["frame"].iloc[u], use


def main():
    _, b, u, frame, use = setup()
    peer = rotate(b["live"])

    def errors(q, head=False):
        v = q[..., :10].copy()
        if not head:
            v[..., 7] = q[..., 12]
        return dict(zip(TASK, ((v - b["y"]) ** 2).sum(1).T, strict=True))

    rows = []
    for s in SPLIT:
        q = read(u, s, "answer")
        score = errors(q)
        cycle = q[np.arange(len(u))[:, None], peer] * b["live"][..., None]
        tests = dict(head=dict(safe=errors(q, True)["safe"]), cycle=errors(cycle))
        for k in ("blank", "still") + (TEST if s == "strict" else ()):
            tests[k] = errors(read(u, s, k), k == "direct")
        record(rows, s, frame, use, score, tests)
        extra = dict(
            open=b["opened"], multiple=b["eligible"].sum(1) >= 2, quiet=b["eligible"].any(1) & (b["death"].min(1) > 63)
        )
        record(rows, s, frame, extra, score, {k: tests[k] for k in ("blank", "still", "head")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sinhalitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='safe' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
