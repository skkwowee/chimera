"""Kornerupine. Paired development Brier by future role and clock.

Ten squared errors summed per task. This includes players already out
of the round, whose probability and target are both zero. Swap assigns
the forecast of the next live teammate, retaining each team's total.
The direct baseline shares the encoder. Direct-only role training
retains the plant and both win losses. Series bootstrap at fixed fits.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks, stats
from gapfresh16 import rotate
from iolitenet16 import data
from kornerupinebank16 import FILE, TASK
from kornerupinenet16 import OUT, SPLIT, TEST, add, path
from sugiliteplan16 import read as previous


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


def record(rows, s, frame, use, score, tests):
    for k, ref in tests.items():
        for tag, mask in use.items():
            for key, v in ref.items():
                a, b = score[key][mask], v[mask]
                rows.append(
                    dict(
                        split=s,
                        scope=tag,
                        task=key,
                        ref=k,
                        n=len(a),
                        score=a.mean(),
                        base=b.mean(),
                        gain=(b - a).mean(),
                        **stats(frame[mask], b - a),
                    )
                )


def main():
    z, b, u, frame, use = setup()
    obs = np.eye(3)[b["plant_site"]]
    y = b["win_t"]
    peer = rotate(b["at_read"])

    def roles(a, swap=False):
        p = a.reshape(len(u), 10, 7)
        if swap:
            p = p[np.arange(len(u))[:, None], peer] * b["at_read"][..., None]
        v = ((p - b["roles"]) ** 2).sum(1)
        return dict(zip(TASK, v.T, strict=True))

    def site(q):
        return dict(
            site=((q[:, :3] - obs) ** 2).sum(1), plant=(q[:, 2] - obs[:, 2]) ** 2, win=(q[:, 3:6].sum(1) - y) ** 2
        )

    rows = []
    for s in SPLIT:
        q = read(u, s, "role")
        score = site(q) | roles(q[:, 7:77])
        tests = dict(
            head=roles(q[:, 77:]) | dict(win=(q[:, 6] - y) ** 2),
            swap=roles(q[:, 7:77], True),
            previous=site(previous(u, s, "choice")),
        )
        for k in ("freeze", "empty") + (TEST if s == "strict" else ()):
            a = read(u, s, k)
            tests[k] = site(a) | (roles(a[:, 77:]) if k == "direct" else roles(a[:, 7:77]))
        record(rows, s, frame, use, score, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kornerupinescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='support' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
