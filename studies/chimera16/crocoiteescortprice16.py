"""Measure incremental win value from carrier pressure and forecast
fatal loss. All predictions evaluated on held C4 boards only."""

import numpy as np
import omphacitecue16 as m
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteescortguard16 import FILE, build, g, objective
from crocoitepursejoint16 import FILE as PRIOR


def main():
    z, d, a, x, _ = build()
    b, make = objective(z, d, a)
    q = np.flatnonzero(b["has"])
    u = a["s"][q]
    ids, r = np.unique(z["r"][u], return_inverse=True)
    plan = units(dict(r=ids), r, dict(all=q >= 0, first=a["init"][q], late=a["thin"][q] <= 2, many=b["alt"][q]))
    state = np.c_[x["both"], make("full")][q]
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as old:
        np.testing.assert_array_equal(f["u"], u)
        y = np.c_[old["plant"][q], a["win"][q]]
        loss = f["y"][:, 0]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pred = {k: np.zeros_like(y) for k in ("direct", "pressure", "full", "base", "swap")}
            pred["path"] = np.c_[old[key + "fullplant"][q], old[key + "fullpath"][q]]
            pred["pooled"] = np.c_[old[key + "fullpre"][q], old[key + "fulldirect"][q]]
            for train, test in zip(tr[:, u], te[:, u], strict=True):
                xx, st = m.transform(state, train)
                xt = st(state[test])
                for j in range(2):
                    target = y[train, j]
                    pred["direct"][test, j] = m.expit(xt @ m.logistic(xx, target, penalty=120))
                    beta = m.logistic(np.c_[xx, loss[train] * 4], target, penalty=120)
                    v = xt @ beta[:-1]
                    for k in ("pressure", "full", "base", "swap"):
                        p = f[key + k][test, 0]
                        pred[k][test, j] = (1 - p) * m.expit(v) + p * m.expit(v + beta[-1] * 4)
            score(
                rows, d, plan, split, "value", {k: (v - y) ** 2 for k, v in pred.items()}, ["plant", "win"], "pressure"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
