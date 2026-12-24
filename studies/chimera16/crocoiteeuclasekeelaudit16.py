"""Calibration by kill-time access. A nonnegative margin is only a reach estimate."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    a = read("access", store)
    w = read("route", store)
    c = read("control", store)
    p = read("pool", store)
    q = read("next", store)
    s = read("clock", store)
    margin = s["margin"]
    live = a["live"][:, 5:].sum(1)
    viable = (margin >= 0).sum(1)
    groups = dict(
        all=live > 0,
        single=live == 1,
        last=(viable == 1) & (live > 1),
        none=viable == 0,
        multiple=viable > 1,
        prior=a["prior"],
        ended=a["end"] < 128,
        trade=q["state"] == 1,
        repeat=q["state"] == 2,
        other=q["state"] == 3,
        quiet=q["state"] == 0,
    )
    print("counts", [(name, m.sum()) for name, m in groups.items()])
    for k, _, _ in folds(b, src):
        for tag, prob in dict(
            grid=w[k + "grid3"], local=w[k + "local3"], core=p[k + "core0p30"][len(src) :], gap=c[k + "gap8"]
        ).items():
            for scope, mask in groups.items():
                for band in [-1, 0, 1, 2, 3, 4] if scope == "all" else [-1]:
                    m = mask if band < 0 else mask & ((prob * 5).astype(int) == band)
                    if not m.any():
                        continue
                    y = s["y"][m]
                    rows.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            model=tag,
                            band=band,
                            anchors=m.sum(),
                            rounds=len(np.unique(a["r"][m])),
                            predicted=prob[m].mean(),
                            observed=y.mean(),
                            brier=((prob[m] - y) ** 2).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
