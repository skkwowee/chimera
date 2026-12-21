"""Does the direction of the first gun kill change with forecast delay?

Allow a single regularized slope in the time of the first gun kill for
each feature of reticledir16. Only the training data or diagnostic scores
use a realized delay. Issue all four predictions for each legal pair.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from reticleboard16 import load
from reticledir16 import EXTRA, SUPPORT, mat
from reticleevent16 import data
from scipy.special import expit
from triggergrid16 import bins
from volleyfirst16 import folds


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = load()
    t = data()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    x = mat(z, SUPPORT + EXTRA)
    idx = np.flatnonzero(t["known"])
    obs = x[idx, t["pair"][idx]].astype(float)
    y = t["kill"][idx]
    time = bins(t)[idx]
    slope = np.array([1.0, 0.55, 0.0, -0.5])
    train = np.c_[obs, slope[time, None] * obs, slope[time]]
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        use, groups = folds(d, r, n, split)
        p = np.zeros((len(r), 4, 25))
        for a, b in groups:
            tr = a[idx]
            model = fitlog(train[tr], y[tr], 0.15)
            beta = model.coef_[0]
            j = obs.shape[1]
            base = x[b] @ beta[:j] + model.intercept_[0]
            delta = x[b] @ beta[j:-1] + beta[-1]
            p[b] = expit(base[:, None, :] + slope[None, :, None] * delta[:, None, :])
        np.savez(OUT / f"triggeraim-{split}-local.npz", r=r[use], bytime=p[use])
        with np.load(OUT / f"reticledir-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            a, b = sides(f["full"][:, :50])
            base = a / (a + b).clip(min=1e-90)
        for k in range(5):
            mask = use[idx] & ((time == k) | (k == 4))
            ids = idx[mask]
            where = np.searchsorted(np.flatnonzero(use), ids)
            target = y[mask]
            pair = t["pair"][ids]
            old = (base[where, pair] - target) ** 2
            new = (p[ids, time[mask], pair] - target) ** 2
            frame = d.iloc[r[ids]]
            wt = np.ones(len(ids)) / len(ids)
            rows.append(
                dict(
                    split=split,
                    interval=["1-31", "32-63", "64-159", "160-320", "all"][k],
                    n=len(frame),
                    base=wt @ old,
                    brier=wt @ new,
                    gain=wt @ (old - new),
                    **compare(frame, old - new, wt),
                )
            )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "triggeraim.csv", index=False)
    print(df.iloc[:5, :6].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
