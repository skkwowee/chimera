"""Chrysoberyl. Net, durable and win scores over all preplant reads.

Evaluate paired three-way distributions with even change as null.
Durable requires positive net change at every tick from +3 to +5 s.
First-only still learns second-kill edges, but conversion pools across
all continuations. Direct-only receives direct losses exclusively.
Primary strict first net vs first-only. Development only.
"""

import numpy as np
import pandas as pd
from cassiteritecheck16 import pooled as past
from chrysoberylpool16 import MAIN, TEST, durable, labels, path
from lazulitecheck16 import pooled as old
from lazulitescore16 import OUT, SPLIT, brier, net, parts, record, setup


def pooled(b, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return f["pred"].astype(float) / 65535


def main():
    _, b, _, fr, use = setup()
    gap = net(b)
    held = durable(b)
    y = labels(b)
    who = parts(y[..., 3])[2]
    together = parts(y[..., 6])[2]
    back = parts(y[..., 7])[2]
    print("net, durable", gap.sum(0), held.sum(0))

    def metrics(q, head=False):
        i = 2 if head else 0
        g = q[..., i : i + 2]
        h = q[..., 4 + i : 6 + i]
        out = dict(net=brier(g - gap), hold=brier(h - held), win=(q[..., 14] - b["win_t"]) ** 2)
        if not head:
            out.update(
                opening=brier(q[..., 8:10] - who),
                follow=brier(q[..., 10:12] - together),
                response=brier(q[..., 12:14] - back),
            )
        return out

    rows = []
    for s in SPLIT:
        q = pooled(b, s, "link")
        tests = dict(
            head=metrics(q, True),
            lazulite=dict(net=brier(old(b, s, "pool")[:, :2] - gap)),
            cassiterite=dict(net=brier(past(b, s, "line")[:, :2] - gap)),
        )
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(pooled(b, s, k), k == "direct")
        record(rows, s, fr, use, metrics(q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylcheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='net' and ref=='first'").to_string(index=False))


if __name__ == "__main__":
    main()
