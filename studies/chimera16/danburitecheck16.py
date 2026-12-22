"""Danburite. Score 24 reply paths, regroup by victim, and price wins.

Ten named victim probabilities include a complementary null when
scoring. Direct categorical heads share the tower. Wrong rotates
probabilities among living teammates after inference. Strict first
preplant read is primary. Development only.
"""

import numpy as np
import pandas as pd
from danburitefight16 import TEST, path, target
from danburitescore16 import OUT, SPLIT, combine, four, read, record, setup, states
from gapfresh16 import rotate


def brier(a):
    return (a * a).sum(1) + a.sum(1) ** 2


def main():
    _, b, u, frame, use = setup()
    y = target(b)
    peer = rotate(b["live"])
    item = b["items"][..., 0]

    def errors(q, head=False, swap=False):
        p = q[:, 24:48] if head else q[:, :24]
        price = q[:, 52:56] if head else q[:, 48:52]
        v = p[:, :20].reshape(len(p), 10, 2)
        if swap:
            v = v[np.arange(len(p))[:, None], peer] * b["live"][..., None]
        d = v - y[:, 50:70].reshape(v.shape)
        metrics = dict(
            victim=brier(d.sum(2)),
            untraded=brier(d[:, :, 0]),
            trade=brier(d[:, :, 1]),
            carrier=(d[:, :, 0] * item).sum(1) ** 2,
            first=(d.sum((1, 2))) ** 2,
            reply=d[:, :, 1].sum(1) ** 2,
            side=brier(d[:, :, 0].reshape(-1, 2, 5).sum(2)),
        )
        if swap:
            return metrics
        metrics["path"] = ((p - y[:, 50:74]) ** 2).sum(1)
        if not head:
            t = q[:, 56:96].reshape(-1, 4, 10) - y[:, :40].reshape(-1, 4, 10)
            metrics["time"] = brier(t.reshape(-1, 40))
            metrics["late"] = brier(t[:, 2:].sum(1))
            back = q[:, 96:].reshape(-1, 4, 10) - y[:, :40].reshape(-1, 4, 10) * b["trade"][:, None]
            metrics["late_safe"] = brier((t - back)[:, 2:].sum(1))
        return metrics | four(price, states(b))

    rows = []
    for s in SPLIT:
        p = read(u, s, "reply", path)
        tests = dict(
            head=errors(p, True), wrong=errors(p, False, True), race=four(combine(read(u, s, "race")), states(b))
        )
        for k in ("pool", "empty") + (TEST if s == "strict" else ()):
            tests[k] = errors(read(u, s, k, path), k == "direct")
        record(rows, s, frame, use, errors(p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "danburitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='untraded' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
