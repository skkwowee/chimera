"""Benitoite. Retrospective head-to-head against the Brookite direct win baseline.

Same eligible rows and development folds. The new regression changes the
inputs, scaling, penalty and symmetry together. Compare to the new model
without sightlines to separate some effects. Rounds already used for
model selection. Later death flags only diagnose where the gains arise.
Test agreement on same-tick decisions from opposite sides. Compare the
former forecasts to their arithmetic mean at these overlapping clocks,
in the same orientation as the quiet teammates.
"""

import numpy as np
import pandas as pd
from benitoitewin16 import OUT, SPLIT, forecasts, masks, record, saved
from brookitewin16 import forecasts as old


def main():
    z = saved()
    rows = []
    ix = masks(z)
    key = np.c_[z["r"], z["tick"]]
    _, idx, g, count = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    flip = z["order"][:, 0] >= 5

    def pool(q):
        t = np.where(flip, 1 - q, q)
        p = (np.bincount(g, weights=t) / count)[g]
        return np.where(flip, 1 - p, p)

    flag = ix["first"]
    once = np.zeros(len(flag), bool)
    once[idx] = True
    scope = dict(
        all=ix["all"],
        first=flag,
        unique=once,
        shared=once & (count[g] > 1),
        early=flag & (z["dead"].min(1) <= 32),
        clear=flag & (z["dead"].min(1) > 32),
    )
    for s in SPLIT:
        p = forecasts(z, s)
        p["previous"] = old(z, s)["direct"]
        p["pooled"] = pool(p["previous"])
        np.testing.assert_allclose(pool(p["direct"]), p["direct"], atol=2e-5)
        for k, w in [("direct", "previous"), ("direct", "pooled"), ("stock", "previous"), ("direct", "stock")]:
            record(rows, z, s, k, w, dict(win=(z["win"] - p[k]) ** 2), dict(win=(z["win"] - p[w]) ** 2), scope)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benitoiteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and ref=='previous' and model=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
