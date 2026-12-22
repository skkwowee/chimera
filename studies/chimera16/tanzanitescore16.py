"""Tanzanite. Score first fire and the consequences of the first shot.

Equal episode weights for all quiet reads. Score each endpoint over
five player slots and a no-qualifier category. Compare against the
direct branch trained at equal update budget with the same encoder,
separate trunks, projection and ownership controls and the linear
choice refit on the previous projected features. Late is a unique
first shooter after at least a second. Intervals resample series on
fixed held development predictions. No held predictions enter fitting.
"""

import numpy as np
import pandas as pd
from fusehunt16 import fit
from garnetcue16 import stats
from history16 import development
from tanzanitenet16 import BANK, OUT, SPLIT, TASK, TEST, path


def data():
    with np.load(BANK) as f:
        z = dict(f)
    z["frame"] = development()[0].iloc[z["r"]].reset_index(drop=True)
    return z


def read(z, s, k="both", fn=path):
    with np.load(fn(s, k)) as f:
        for c in ("r", "tick"):
            np.testing.assert_array_equal(f[c], z[c])
        return f["pred"].astype(float)


def linear(z, s):
    a = z["linear"]
    y = z["label"][:, 0].astype(float)
    r = np.repeat(np.arange(len(y)), 5)
    out = np.zeros_like(y)
    for u, b in zip(*z[s], strict=True):
        out[b] = fit(a.reshape(len(r), -1), y.reshape(len(r), -1), r, u, b).reshape(-1, 5, len(TASK))
    assert (out > 0).all() and (out.sum(1) < 1).all()
    return out


def masks(z):
    r = z["r"]
    first = np.r_[True, np.diff(r) != 0]
    assert first.sum() == len(np.unique(r))
    fresh = z["fresh"][:, 0]
    strong = (fresh * (z["pos"][:, 0, :, 1, 14] > 1.1)).any(1)
    step = z["step"][:, 1].sum((1, 2)) > 0
    active = z["current"][..., :2].any((1, 2, 3))
    return dict(all=np.ones(len(r), bool), first=first, strong=strong, step=step, hidden=~active, clear=active)


def brier(y, p):
    err = y - p
    return (err**2).sum(1) + err.sum(1) ** 2


def record(rows, z, s, model, ref, a, b, mask, team=0):
    y = z["label"][:, team]
    u, w = brier(y, a), brier(y, b)
    for name, ix in mask.items():
        frame = z["frame"][ix]
        for i, k in enumerate(TASK):
            delta = w[ix, i] - u[ix, i]
            rows.append(
                dict(
                    split=s,
                    side=team,
                    scope=name,
                    task=k,
                    model=model,
                    ref=ref,
                    n=ix.sum(),
                    cases=y[ix, :, i].sum(),
                    expected=a[ix, :, i].sum(),
                    score=u[ix, i].mean(),
                    base=w[ix, i].mean(),
                    gain=delta.mean(),
                    **stats(frame, delta),
                )
            )


def main():
    z = data()
    mask = masks(z)
    small = {k: mask[k] for k in ["all", "first"]}
    rows = []
    for s in SPLIT:
        p = read(z, s)
        a = p[:, 0, :, :, 0]
        record(rows, z, s, "tree", "direct", a, p[:, 0, :, :, 1], mask)
        record(rows, z, s, "tree", "direct", p[:, 1, :, :, 0], p[:, 1, :, :, 1], small, 1)
        record(rows, z, s, "tree", "linear", a, linear(z, s), mask)
        if s == "strict":
            for k in TEST:
                b = read(z, s, k)[:, 0, :, :, int(k == "direct")]
                record(
                    rows,
                    z,
                    s,
                    "tree",
                    "direct_only" if k == "direct" else k,
                    a,
                    b,
                    mask if k in ("static", "markers", "quiet", "sound") else small,
                )
        print(s, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tanzanitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and side==0 and task=='clean' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
