"""Scheelite. First scorer, safe time and untraded loss. Development only.

Sum individual Briers over players with at least one live teammate.
Scorer has ten slots plus neither. Role has incoming, self, helper or
neither. Cycling helpers moves only their probabilities and leaves the
other roles fixed. A second competitor composes Petalite independent
first-hit forecasts assuming constant hazards until five seconds.
Paired series resampling holds forecasts fixed.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks
from iolitenet16 import data
from kornerupinescore16 import record
from scheelitebank16 import FILE, TASK
from scheelitenet16 import OUT, SPLIT, TEST, add, path


def read(u, s, k, fn=path):
    with np.load(fn(s, k)) as f:
        np.testing.assert_array_equal(f["u"], u)
        return f["pred"].astype(float) / 65535


def setup():
    z = add(data())
    with np.load(FILE) as f:
        b = dict(f)
    u = b["u"]
    use = dict(all=np.ones(len(u), bool), first=masks(z)["first"][u])
    assert use["first"].sum() == 1777
    return z, b, u, z["frame"].iloc[u], use


from petalitecheck16 import roles
from petalitenet16 import path as prior
from scheelitenet16 import target


def compare(b, p, direct=False):
    if direct:
        return dict(
            zip(
                ("loss", "self", "screen", "safe", "late_safe", "untraded"),
                p[..., 10:16].transpose(2, 0, 1),
                strict=True,
            )
        )
    return dict(zip(TASK, p[..., :10].transpose(2, 0, 1), strict=True))


def compose(b, u, s):
    p = read(u, s, "race", prior)[..., 16:21]
    foe = p[np.arange(len(u))[:, None], b["rival"]]

    def rate(q):
        total = q.sum(-1, keepdims=True).clip(1.0e-8, 0.99999)
        return -np.log1p(-total) * q / total

    r = np.concatenate([rate(p), rate(foe)], -1)
    total = r.sum(-1, keepdims=True).clip(1.0e-8)
    return -np.expm1(-total) * r / total


def metrics(b, z, u):
    obs = target(b)[..., :4].sum(-1)
    valid = b["eligible"]
    swap = roles(z, b, u)

    def brier(d):
        return (((d * d).sum(-1) + d.sum(-1) ** 2) * valid).sum(1)

    def assess(p, k):
        q = p if k == "compose" else p[..., 26:36] if k == "head" else p[..., 16:26]
        if k in ("near", "cycle", "spread"):
            q = q.copy()
            part = q[..., 5:].reshape(-1, 2, 5, 5)
            own = np.eye(5) * part
            part[:] = swap(part - own, k) + own
        result = dict(scorer=brier(q - obs))
        helper = q[..., 5:] * (1 - np.tile(np.eye(5), (2, 1)))
        who = obs[..., 5:] * (1 - np.tile(np.eye(5), (2, 1)))
        result["helper"] = brier(helper - who)
        grouped = np.stack([q[..., :5].sum(-1), q[..., 5:].sum(-1) - helper.sum(-1), helper.sum(-1)], -1)
        result["role"] = brier(grouped - b["y"][..., :3])
        if k in ("near", "cycle", "spread", "compose"):
            return result
        for name, a in compare(b, p, k == "head").items():
            result[name] = (((a - b["y"][..., TASK.index(name)]) ** 2) * valid).sum(1)
        return result

    return assess


def main():
    z, b, u, frame, use = setup()
    assess = metrics(b, z, u)
    rows = []
    for s in SPLIT:
        p = read(u, s, "clock")
        tests = {k: assess(p, k) for k in ("head", "cycle", "near", "spread")}
        tests["compose"] = assess(compose(b, u, s), "compose")
        for k in ("still", "alone") + (TEST if s == "strict" else ()):
            tests[k] = assess(read(u, s, k), "head" if k == "direct" else k)
        record(rows, s, frame, use, assess(p, "clock"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scheelitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='scorer' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
