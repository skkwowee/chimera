"""Hematite. Name the first supporter with real lead to a gunshot.

Primary strict summed fresh Brier vs specialized target-only model.
Always include a residual null class. Given conditions on a fresh
event solely to isolate name assignment. Fired actors cannot have
fresh responses. Report total probability before and after masking.
"""

import numpy as np
import pandas as pd
from garnetscore16 import tasks as base
from hematiteclock16 import MAIN, OUT, SINGLE, TEST, encode, load, path
from hematitenet16 import SPLITS
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for field in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[field], f[field])
        return f["pred"].astype(float)


def tasks(z, p):
    a = base(p)
    del a["late"]
    del a["given"]
    q = p[:, :90].reshape(-1, 5, 3, 6)
    x = q[:, :, 1:, :]
    ok = z["flags"][:, :, 1] == 0
    fresh = x.sum((2, 3)) * ok
    a.update(
        fresh=fresh,
        second=x[:, :, 1].sum(2) * ok,
        secure=x[:, :, :, ::2].sum((2, 3)) * ok,
        convert=x[:, :, :, 2:].sum((2, 3)) * ok,
        avenge=x[:, :, :, 4].sum(2) * ok,
        fresh_any=fresh.sum(1),
        unmasked=x.sum((2, 3)),
        given=fresh / fresh.sum(1, keepdims=True).clip(min=1e-12),
    )
    return a


def truth(z):
    return tasks(z, np.c_[np.eye(91)[encode(z)], z["win"], np.eye(40)[z["label"]]])


def loss(y, p):
    u = y - p
    return u * u if u.ndim == 1 else (u * u).sum(1) + u.sum(1) ** 2


def main():
    z = load()
    d = development()[0]
    y = truth(z)
    rows = []
    masks = {g: (z["fresh"] if g else z["r"] >= 0) for g in (True, False)}
    stat = {g: bootstrap(d, z["r"][m]) for g, m in masks.items()}
    for s in SPLITS:
        main = tasks(z, read(z, s, "cover"))
        for ref in MAIN[1:] + SINGLE + (TEST if s == "strict" else ()):
            other = tasks(z, read(z, s, ref))
            for k, b in main.items():
                if k == "bearing" and ref == "direct":
                    continue
                if ref == "target" and k not in (
                    "fresh",
                    "second",
                    "secure",
                    "convert",
                    "avenge",
                    "fresh_any",
                    "given",
                    "unmasked",
                    "win",
                ):
                    continue
                m = masks[k == "given"]
                a = other[k]
                l1, l2 = loss(y[k], a)[m], loss(y[k], b)[m]
                rows.append(
                    dict(
                        split=s,
                        ref=ref,
                        metric=k,
                        n=m.sum(),
                        obs=y[k][m].sum() / m.sum(),
                        refmean=a[m].sum() / m.sum(),
                        mean=b[m].sum() / m.sum(),
                        base=l1.mean(),
                        score=l2.mean(),
                        **stat[k == "given"](l1 - l2),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hematitescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='fresh'").to_string(index=False))


if __name__ == "__main__":
    main()
