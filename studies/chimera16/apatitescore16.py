"""Apatite. Ordered kills and direction at distinct preplant reads.

Each race has 50 possible pairs and a null. Sum Brier across the
classes. Additional tasks marginalize over either side, the other
player, or the identity of the trade. Evaluate direction for actual
unique gun kills only as a separate diagnostic. Series intervals
hold forecasts fixed. Development only.
"""

import numpy as np
import pandas as pd
from apatitenet16 import FILE, MAIN, OUT, SPLIT, TEST, path
from danburitescore16 import setup as previous
from gapfresh16 import rotate
from kornerupinescore16 import record


def read(b, s, k, fn=path):
    with np.load(fn(s, k)) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        p = f["pred"]
        a = np.zeros((*b["possible"].shape, p.shape[1]))
        a[b["possible"]] = p / 65535
    return a


def setup():
    z, _, u, frame, use = previous()
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["u"], u)
    use["later"] = ~use["first"]
    return z, b, u, frame, use


def brier(d):
    return (d * d).sum(-1) + d.sum(-1) ** 2


def parts(q):
    a = q.reshape(-1, 2, 5, 5)
    return a.sum(3).reshape(-1, 10), a.sum(2)[:, ::-1].reshape(-1, 10), a.sum((2, 3))


def given(p):
    return p[:, 0] / p.sum(1).clip(1.0e-9)


def score(b, p, head=False):
    n = len(p)
    y = b["y"]
    kill = p[..., 6] if head else p[..., 0]
    safe = p[..., 7] if head else p[..., 4]
    diff = kill - y[..., 0]
    shoot, fall, side = parts(diff)
    who = given(parts(kill)[2])
    result = dict(
        pair=brier(diff),
        shooter=brier(shoot),
        victim=brier(fall),
        team=brier(side),
        event=diff.sum(1) ** 2,
        late_safe=brier(safe - y[..., 4]),
        given=(who - (b["a"] < 5)) ** 2,
    )
    if not head:
        diff = p[..., :6] - y
        axes = diff.reshape(n, 2, 25, 6).sum(2)
        first = y[..., 0] * (b["lag"] < 32)[:, None]
        result.update(
            trade=brier(diff[..., 2]),
            live=brier(diff[..., 1]),
            late=brier(diff[..., 3]),
            secure_team=brier(axes[..., 1]),
            late_team=brier(axes[..., 4]),
            hit=brier(diff[..., 5]),
            early=brier(p[..., 8] - first),
        )
    return result


def save(rows, s, frame, use, b, full, tests):
    hit = b["a"] < 10
    subset = {k: dict(given=m.pop("given")) for k, m in tests.items() if "given" in m}
    if subset:
        record(rows, s, frame, {k: v & hit for k, v in use.items()}, full, subset)
        record(rows, s, frame, {"lead": hit & (b["lag"] > 32) & use["first"]}, full, subset)
    record(rows, s, frame, use, full, tests)


def main():
    z, b, u, frame, use = setup()
    n = len(u)
    peer = rotate(b["live"]).reshape(n, 2, 5) % 5
    rows = []
    for s in SPLIT:
        p = read(b, s, "cross")
        a = p[..., 0].reshape(n, 2, 5, 5)
        tests = dict(head=score(b, p, True))
        for k, q in dict(
            wrong_shooter=np.take_along_axis(a, peer[..., None], 2),
            wrong_victim=np.take_along_axis(a, peer[:, ::-1, None, :], 3),
        ).items():
            tests[k] = dict(pair=brier((q * b["possible"].reshape(n, 2, 5, 5)).reshape(n, 50) - b["y"][..., 0]))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = score(b, read(b, s, k), k == "direct")
        save(rows, s, frame, use, b, score(b, p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apatitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='pair' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
