"""Anatase. Evaluate quiet teammates before a shot or further gun damage.

Primary strict target is summed 11-class first shooter/target Brier,
observer sequence versus simultaneous direct head with shared inputs.
Given conditions on actual damage only when scoring. No selection on
future contact elsewhere. Bootstrap series at fixed development fits.
"""

import numpy as np
import pandas as pd
from anatasenet16 import BANK, OUT, SPLIT, TEST, path
from cedarview16 import first
from garnetcue16 import stats
from history16 import development
from tanzanitenet16 import TASK


def data():
    with np.load(BANK) as f:
        z = dict(f)
    z["frame"] = development()[0].iloc[z["r"]].reset_index(drop=True)
    return z


def read(z, s, k, fn=path):
    with np.load(fn(s, k)) as f:
        for c in ("r", "tick"):
            np.testing.assert_array_equal(f[c], z[c])
        return f["pred"].astype(float)


def masks(z):
    n = len(z["r"])
    out = np.zeros(n, bool)
    out[first(z["r"], z["tick"], -np.arange(n))] = True
    return dict(
        all=np.ones(n, bool),
        first=out,
        step=z["activity"][:, :, 0].any(1),
        gun=z["activity"][:, :, 1].any(1),
        silent=~z["activity"].any((1, 2)),
        team=z["team"],
        lost=~z["same"],
    )


def brier(a, y):
    d = a - y
    return (d**2).sum(1) + d.sum(1) ** 2


def errors(z, q, direct=False):
    n = len(q)
    y = z["label"].astype(float)
    pair = q[:, :, 19:24] if direct else q[:, :, 14:19]
    a = pair.reshape(n, 10)
    w = z["weights"].reshape(n, 10)
    cond = a / a.sum(1, keepdims=True).clip(1.0e-10)
    p = q[:, :, 7:14] if direct else q[:, :, :7]
    tasks = brier(p, y)
    out = {k: tasks[:, i] for i, k in enumerate(TASK)}
    out.update(
        pair=brier(a, w),
        person=brier(pair.sum(2), y[:, :, 1]),
        target=brier(pair.sum(1), z["weights"].sum(1)),
        event=(a.sum(1) - w.sum(1)) ** 2,
        given=((cond - w) ** 2).sum(1),
    )
    if not direct:
        out.update(clean_pair=brier(q[:, :, 24:29].reshape(n, 10), (z["weights"] * y[:, :, 3, None]).reshape(n, 10)))
    return out


def record(rows, z, s, m, k, score, other, scope):
    for tag, mask in scope.items():
        for task in score:
            if task not in other:
                continue
            ix = mask & (z["label"][:, :, 1].any(1)) if task == "given" else mask
            u, w = score[task][ix], other[task][ix]
            rows.append(
                dict(
                    split=s,
                    scope=tag,
                    task=task,
                    model=m,
                    ref=k,
                    n=len(u),
                    score=u.mean(),
                    base=w.mean(),
                    gain=(w - u).mean(),
                    **stats(z["frame"][ix], w - u),
                )
            )


def main():
    z = data()
    scope = masks(z)
    small = {k: scope[k] for k in ("all", "first")}
    rows = []
    for s in SPLIT:
        book = {}
        for k in ("observer", "restricted", "counts", "nodir") + (TEST if s == "strict" else ()):
            a = read(z, s, k)
            book[k] = errors(z, a)
            if k in ("observer", "restricted"):
                record(rows, z, s, k, "direct", book[k], errors(z, a, True), small)
        for k in book:
            if k == "observer":
                continue
            m = "restricted" if k.startswith("restricted_") or k == "counts" else "observer"
            record(rows, z, s, m, k, book[m], book[k], scope if k in ("counts", "nodir", "wrong", "still") else small)
        print(s, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anatasescore.csv", index=False, float_format="%.10f")
    print(df.query("task=='pair' and scope=='all' and model=='observer' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
