"""Calibration on all reads and first raw calls, holding call selection fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoileduel16 import loss
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    cal = read("cal", store)
    sel = read("select", store)
    y = z["y"][:, 2]
    ix = g["ix"]
    i = ix[g["h"]]
    r = o["r"][i]
    tick = o["tick"][i]
    rows = []
    for k, _, _ in folds(b, o["src"]):
        q = {name: cal[k + name] for name in ["raw", "nested", "soft"]}
        vals = {tag: loss(g, (p - y)[:, None]) for tag, p in q.items()}
        tests = [("nested", "raw"), ("soft", "raw")]
        compare(rows, d, o["r"][ix], o["core"][ix], 0, "all", k[:-1], vals, tests, ["time", "side", "edge"])
        for cut in [0.1, 0.2, 0.3, 0.4]:
            q["selected"] = sel[k + str(cut)]
            tests = [("selected", "raw"), ("selected", "nested")]
            a = np.flatnonzero(o["core"][i] & (q["raw"] >= cut))
            order = a[np.lexsort((-q["raw"][a], tick[a], r[a]))]
            mask = np.zeros(len(i), bool)
            mask[order[np.unique(r[order], return_index=True)[1]]] = True
            vals = {tag: np.c_[(p - y) ** 2, p, y] for tag, p in q.items()}
            compare(rows, d, r, mask, 0, str(cut), k[:-1], vals, tests, ["brier", "mean", "rate"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilealerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
