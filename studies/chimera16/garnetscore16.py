"""Garnet. Evaluate at each wound clock separately. Development only.

Sum squared errors including implicit null. Given conditions on an
actual unique helper to isolate role assignment. The model predicts
before this selection. Bootstrap series at fixed predictions.
"""

import numpy as np
import pandas as pd
from garnetalert16 import MAIN as SECOND
from garnetalert16 import TEST as EXTRA
from garnetalert16 import path as alert
from garnetnet16 import MAIN, SPLITS, TEST, path
from garnetsense16 import OUT, load
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, k, aug=False):
    with np.load((alert if aug else path)(s, k)) as f:
        for field in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[field], f[field])
        return f["pred"].astype(float)


def tasks(p):
    q = p[:, :90].reshape(-1, 5, 3, 6)
    reply = q.sum((2, 3))
    return dict(
        reply=reply,
        joint=p[:, :90],
        any=reply.sum(1),
        given=reply / reply.sum(1, keepdims=True).clip(1e-9),
        survive=q[:, :, :, ::2].sum((2, 3)),
        trade=q[:, :, :, 4:].sum((2, 3)),
        finish=q[:, :, :, 2:].sum((2, 3)),
        safe=q[:, :, :, 4].sum(2),
        late=q[:, :, 2].sum(2),
        win=p[:, 91],
        bearing=p[:, 92:].reshape(-1, 10, 4).sum(2),
    )


def truth(z):
    return tasks(np.c_[np.eye(91)[z["code"]], z["win"], np.eye(40)[z["label"]]])


def score(p, y):
    out = {}
    for k, a in tasks(p).items():
        diff = a - y[k]
        out[k] = diff**2 if diff.ndim == 1 else (diff**2).sum(1) + diff.sum(1) ** 2
    return out


def main():
    z = load()
    d = development()[0]
    y = truth(z)
    rows = []
    scopes = {}
    for age in (0, 16, 32):
        for given in (True, False):
            m = (z["age"] == age) & ((y["any"] > 0) if given else True)
            scopes[age, given] = m, bootstrap(d, z["r"][m])
    for mode, main, extra in [("grid", MAIN, TEST), ("share", SECOND, EXTRA)]:
        aug = mode == "share"
        for s in SPLITS:
            b = score(read(z, s, mode, aug), y)
            for ref in main[1:] + (extra if s == "strict" else ()):
                a = score(read(z, s, ref, aug), y)
                for age in (0, 16, 32):
                    for k, c in b.items():
                        if k != "win" and ref == "winner":
                            continue
                        if k == "bearing" and ref in ("base", "direct"):
                            continue
                        m, stat = scopes[age, k == "given"]
                        rows.append(
                            dict(
                                split=s,
                                age=age,
                                model=mode,
                                ref=ref,
                                metric=k,
                                n=m.sum(),
                                base=a[k][m].mean(),
                                score=c[m].mean(),
                                **stat((a[k] - c)[m]),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "garnetscore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and age==16 and metric=='reply'").to_string(index=False))


if __name__ == "__main__":
    main()
