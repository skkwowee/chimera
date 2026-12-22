"""Lazulite. Retained and reversed first kill outcomes.

Pair scores sum 51 squared errors with the residual null category.
The net target is T gaining, CT gaining or neither, allowing non-gun
losses. Net approximation here assigns unresolved kills to neither.
Separate Pool includes those residual gains. Primary first delayed
retained pair vs direct on held development series.
"""

import numpy as np
import pandas as pd
from apatitescore16 import brier, parts
from apatitescore16 import read as read_old
from danburitescore16 import setup as previous
from gapfresh16 import rotate
from kornerupinescore16 import record
from lazulitenet16 import FILE, MAIN, OUT, SPLIT, TEST, path


def read(b, s, k, fn=path):
    return read_old(b, s, k, fn)


def setup():
    z, _, u, frame, use = previous()
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["u"], u)
    use["later"] = ~use["first"]
    return z, b, u, frame, use


def net(b):
    return np.stack([b["gap"] > 0, b["gap"] < 0], 1).astype(float)


def score(b, p, head=False):
    y = b["y"]
    result = {}
    for key, i, j in (("first_pair", 0, 8), ("retain", 3, 9), ("late", 4, 10), ("quiet", 5, 11)):
        d = p[..., j if head else i] - y[..., i]
        result[key] = brier(d)
        if i:
            killer, victim, side = parts(d)
            result[key + "_side"] = brier(side)
            if i == 4:
                result["shooter"] = brier(killer)
                result["victim"] = brier(victim)
    if not head:
        for name, j in (("trade", 2), ("live", 1), ("lost", 6), ("quick", 7)):
            result[name] = brier(p[..., j] - y[..., j])
        gain = parts(p[..., 3])[2] + parts(p[..., 6])[2][:, ::-1]
        result["net"] = brier(gain - net(b))
    return result


def main():
    z, b, u, frame, use = setup()
    peer = rotate(b["live"]).reshape(len(u), 2, 5) % 5
    rows = []
    for s in SPLIT:
        p = read(b, s, "team")
        tests = dict(head=score(b, p, True))
        a = p[..., 4].reshape(-1, 2, 5, 5)
        for k, q in dict(
            shooter_swap=np.take_along_axis(a, peer[..., None], 2),
            victim_swap=np.take_along_axis(a, peer[:, ::-1, None, :], 3),
        ).items():
            tests[k] = dict(late=brier((q * b["possible"].reshape(-1, 2, 5, 5)).reshape(-1, 50) - b["y"][..., 4]))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = score(b, read(b, s, k), k == "direct")
        record(rows, s, frame, use, score(b, p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lazulitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='late' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
