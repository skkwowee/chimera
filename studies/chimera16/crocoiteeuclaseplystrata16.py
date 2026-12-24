"""Nearest opposing pair behind a static obstruction. Stratify by line and detour length."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read, weave
from crocoiteeuclasehankdistill16 import store as hank
from crocoiteeuclaseplywall16 import store


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", filament)
    rows = []

    h = read("data", weave)
    nav = read("nav", store)
    p = read("route", store)
    m = read("mass", hank)
    i, u, v = h["i"], h["u"], h["v"]
    valid = (i < len(r)) & (u < 5)
    ids = np.flatnonzero(valid)
    dist = nav["direct"][:, -1]
    order = ids[np.lexsort((ids, dist[ids], i[ids]))]
    pick = order[np.unique(i[order], return_index=True)[1]]
    np.testing.assert_array_equal(i[pick], np.arange(len(r)))
    rev = read("bend", store)["rev"][pick]
    line = dist[pick]
    path = np.minimum(nav["route"][pick, -1], nav["route"][rev, -1])
    wall = ~h["wall0"][i[pick], u[pick], v[pick]] & ~h["wall0"][i[pick], v[pick], u[pick]]
    ok = nav["valid"][pick, -1] & nav["valid"][rev, -1]
    yes = f["state"] > 0
    exact = yes & (((f["a"] == u[pick]) & (f["v"] == v[pick])) | ((f["a"] == v[pick]) & (f["v"] == u[pick])))
    for low, high in [(0, 400), (400, 800), (800, 1200), (1200, 2000)]:
        for gap in [False, True]:
            keep = ok & wall & (line >= low) & (line < high) & ((path - line >= 500) == gap)
            if not keep.any():
                continue
            count = np.bincount(r[keep])
            w = 1 / count[r[keep]]
            w /= w.sum()

            def avg(x, w=w, keep=keep):
                return w @ x[keep]

            rows.append(
                dict(
                    low=low,
                    high=high,
                    long_detour=gap,
                    rounds=sum(count > 0),
                    reads=sum(keep),
                    distance=avg(line),
                    route=avg(path),
                    fast=avg(m["early"]),
                    any=avg(yes),
                    exact=avg(exact),
                    feet=avg(1 - p["strict_feetmass"][:, 0]),
                    focus=avg(1 - p["strict_focusmass"][:, 0]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplystrata.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
