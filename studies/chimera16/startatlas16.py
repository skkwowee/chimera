"""Project candidate path directions onto every living player at cutoff.

Use startlane's uniform directed-center census, measured in three
distance bands. Store slot-aligned predictors separately from outcomes.
"""

import numpy as np
import pandas as pd
from commitwave16 import data
from history16 import OUT, development
from startlane16 import geometry


def main():
    d, h, _, _ = development()
    g, t = data()
    r = t["r"]
    i, j = np.where(g["live"])
    z = geometry(d, h, g, t, i, j)
    store = dict(r=r)
    for key in ("area", "now", "lag", "peer", "motion", "anchored"):
        value = z[key]
        a = np.zeros((len(r), 10, *value.shape[1:]), value.dtype)
        a[i, j] = value
        assert np.isfinite(a).all()
        store[key] = a
    np.savez(OUT / "startatlas-local.npz", **store)
    count = z["area"].reshape(-1, 3, 3)
    bucket = d["map"].to_numpy()[r[i]]
    rows = []
    for m in ["all", *sorted(np.unique(bucket))]:
        for side in [0, 1]:
            sel = (j // 5 == side) & ((bucket == m) | (m == "all"))
            rows.append(
                dict(
                    map=m,
                    side=["T", "CT"][side],
                    n=sel.sum(),
                    anchored=z["anchored"][sel].sum(),
                    available=(count[sel, :, 2].max(1) > 0).sum(),
                    toward=(count[sel, :, 0].max(1) > 0).sum(),
                    away=(count[sel, :, 1].max(1) > 0).sum(),
                    fraction=count[sel, :, 0].mean(),
                    yaw=z["now"][sel, :, :, 0].mean(),
                    velocity=z["motion"][sel, :, :, 0].mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "startatlas.csv", index=False)


if __name__ == "__main__":
    main()
