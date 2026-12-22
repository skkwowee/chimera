"""Rhenite. Recheck the +38 team win head against friendly material.

Fit a small logistic baseline on all training windows. Include only
score, friendly gear, HP, time and side. Score only held exact windows.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from history16 import development
from rhenitesplit16 import SPLITS, predict, tasks
from rhenitewide16 import OUT, load
from rotateroute16 import bootstrap
from scipy.special import expit


def main():
    z = load()
    m = z["exact"]
    p = z["x"][:, :, -1]
    a, b = z["counts"][:, :, -1].T
    h = z["live"]
    own = (p[:, :, 5:8] * h[:, :, None]).sum(1)
    x = np.c_[a, b, a - b, np.log(a / b), a == 1, b == 1, z["side"], z["clock"], own, own / a[:, None]]
    y = z["win"].astype("f")
    keys = {k: z[k][m] for k in ("r", "tick", "v")}
    stat = bootstrap(development()[0], keys["r"])
    rows = []
    for s in SPLITS:
        direct = np.zeros_like(y)
        for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
            w = scale(x, tr)(x)
            direct[te] = expit(w[te] @ logistic(w[tr], y[tr]))
        q = tasks(predict(keys, s, "together"))["win"]
        preds = dict(material=direct[m], together=q, mix=(q + direct[m]) / 2)
        for ref, key in [("material", "together"), ("material", "mix"), ("together", "mix")]:
            u = (preds[ref] - y[m]) ** 2
            v = (preds[key] - y[m]) ** 2
            rows.append(dict(split=s, model=key, ref=ref, n=len(v), base=u.mean(), score=v.mean(), **stat(u - v)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rhenitebase.csv", index=False, float_format="%.10f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
