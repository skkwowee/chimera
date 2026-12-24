"""Disentangle wrong timing, orientation and identity among first kill calls."""

import numpy as np
import pandas as pd
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    i = g["ix"][g["h"]]
    r = o["r"][i]
    tick = o["tick"][i]
    y = z["y"][:, 2]
    exists = np.bincount(g["h"], y)[g["h"]] > 0
    rows = []
    for k, _, _ in folds(b, o["src"]):
        for tag in ["motion", "now", "nowhelp"]:
            q = z[k + tag][:, 2]
            for cut in [0.1, 0.2, 0.3, 0.4]:
                ids = np.flatnonzero(o["core"][i] & (q >= cut))
                order = ids[np.lexsort((-q[ids], tick[ids], r[ids]))]
                a = order[np.unique(r[order], return_index=True)[1]]
                exact = y[a]
                later = (g["kill"][a] <= 128) & ~exact
                reverse = y[g["reverse"][a]]
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        calls=len(a),
                        correct=sum(exact),
                        false=sum(~exact),
                        any_order=sum(exact | later),
                        additional=sum(later),
                        opposite_first=sum(reverse),
                        no_unique_first=sum(~exists[a]),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilemiss.csv", index=False)


if __name__ == "__main__":
    main()
