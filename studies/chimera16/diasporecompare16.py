"""Diaspore. Separate opening-hit forecasts and conditional conversion.

Score every preplant pause as well as a diagnostic knowing the actual
first hit. The latter uses the forecast joint mass divided by the
probability of that hit. Given the hit, predict same-tick kill, delayed
kill, reversal or residual. No held labels alter the original forecast.
Primary strict first immediate pair score vs blank equipment.
"""

import numpy as np
import pandas as pd
from cerussitephase16 import path as old
from diasporehit16 import MAIN, TEST, path, target
from diasporepool16 import loadkit
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def truth(b):
    y = target(b)
    first, instant, later, back, kill, trade, keep, live, quiet = np.moveaxis(
        y[..., [1, 2, 3, 10, 6, 8, 9, 7, 11]], -1, 0
    )
    return np.stack(
        [first, instant, later, back, kill, trade, keep, live, quiet, kill & ~y[..., 0], back & ~y[..., 0]], -1
    )


def main():
    z, b, u, fr, use = setup()
    true = truth(b)
    hit = true[..., 0]
    i = hit.argmax(1)
    valid = hit.any(1)
    slot = np.arange(50)
    rev = (1 - slot // 25) * 25 + slot % 5 * 5 + slot % 25 // 5
    now = loadkit(z, b)[1][:, 2]
    a = i // 5
    v = i % 5 + 5 * (a < 5)
    ix = np.arange(len(i))
    awp = (now[ix, a] == "awp") ^ (now[ix, v] == "awp")
    print("totals", true.sum((0, 1)), "unique first hit with one AWP", sum(awp & valid))

    def observed(p):
        mass = p[ix, i, 0]
        raw = np.column_stack([p[ix, i, 1], p[ix, i, 2], p[ix, rev[i], 3]])
        return raw / np.maximum(1.0e-6, np.maximum(raw.sum(1), mass))[:, None]

    known = observed(true.astype(float))

    def metrics(q, direct=False):
        p = q[..., 11:] if direct else q[..., :11]
        d = p - true[..., : p.shape[-1]]
        names = (
            "hit",
            "instant",
            "later",
            "reverse",
            "kill",
            "trade",
            "retain",
            "survive",
            "quiet",
            "delayed",
            "late_reverse",
        )
        out = {key: brier(d[..., j]) for j, key in enumerate(names[: d.shape[-1]])}
        shoot, fall, team = parts(d[..., 1])
        out.update(shooter=brier(shoot), victim=brier(fall), side=brier(team), frequency=d[..., 1].sum(1) ** 2)
        return out

    rows = []
    for s in SPLIT:
        p = read(b, s, "kit", path)
        tests = dict(head=metrics(p, True))
        q = read(b, s, "road", old)
        tests["phase"] = {
            name: brier(q[..., i0] - true[..., j])
            for name, i0, j in (("hit", 4, 0), ("kill", 0, 4), ("retain", 1, 6), ("quiet", 2, 8))
        }
        given = {}
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            arr = read(b, s, k, path)
            tests[k] = metrics(arr, k == "direct")
            if k != "direct":
                given[k] = dict(convert=brier(observed(arr) - known))
        record(rows, s, fr, use, metrics(p), tests)
        record(
            rows,
            s,
            fr,
            dict(given=valid, one_awp=valid & awp, others=valid & ~awp),
            dict(convert=brier(observed(p) - known)),
            given,
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diasporecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='instant' and ref=='empty'").to_string(index=False))


if __name__ == "__main__":
    main()
