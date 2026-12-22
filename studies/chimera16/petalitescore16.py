"""Petalite. Paired development errors on individual exposure.

Sum ten binary Briers per clock, masking players without a living
teammate unless explicitly testing all live slots. Each player has
their own first hit and may be a responder on another edge. No shared
null across victims. Series bootstrap holds forecasts fixed.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks
from gapfresh16 import rotate
from iolitenet16 import data
from kornerupinescore16 import record
from petalitebank16 import FILE, TASK
from petalitenet16 import OUT, SPLIT, TEST, add, path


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


def score(b, p):
    diff = p - b["y"]
    d = diff * b["eligible"][..., None]
    signed = d.reshape(len(d), 2, 5, 8).sum(2)
    return dict(zip(TASK, (d * d).sum(1).T, strict=True)) | dict(
        net=(signed[:, 0, 2] - signed[:, 1, 2]) ** 2, all_late=(diff[..., 4] ** 2).sum(1)
    )


def main():
    z, b, u, frame, use = setup()
    peer = rotate(b["live"])
    rows = []
    for s in SPLIT:
        p = read(u, s, "race")
        cycle = p[np.arange(len(u))[:, None], peer, :8] * b["live"][..., None]
        tests = dict(head=score(b, p[..., 8:16]), cycle=score(b, cycle))
        for k in ("still", "alone") + (TEST if s == "strict" else ()):
            q = read(u, s, k)
            tests[k] = score(b, q[..., 8:16] if k == "direct" else q[..., :8])
        record(rows, s, frame, use, score(b, p[..., :8]), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petalitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='late_alone' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
