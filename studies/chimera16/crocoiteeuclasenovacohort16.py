"""Hold the original tail and the newly crossing rows fixed across adjustments."""

import numpy as np
import pandas as pd
from crocoiteeuclasenovatail16 import FILE, OUT, SPLITS, load, losses


def main():
    b, z, d, _ = load()
    _, r = np.unique(z["r"][b["s"]], return_inverse=True)
    w = 1 / np.bincount(r)[r]
    y = b["win"].astype(float)
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            a = f[k + "anchor"]
            u = f[k + "finish"]
            edge = np.minimum(a, 1 - a)
            enter = (edge >= 0.02) & (np.minimum(u, 1 - u) < 0.02)
            for scope, ix in dict(tail=edge < 0.1, extreme=edge < 0.02, new=enter).items():

                def avg(x, ix=ix):
                    return np.average(x[ix], weights=w[ix])

                for name in ("anchor", "finish", "cap", "taper", "equal"):
                    p = f[k + name]
                    err = losses(y, p)
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            n=ix.sum(),
                            observed=avg(np.where(a > 0.5, 1 - y, y)),
                            forecast=avg(np.where(a > 0.5, 1 - p, p)),
                            brier=avg(err[:, 0]),
                            logloss=avg(err[:, 1]),
                            below=(np.minimum(p, 1 - p) < 0.02).sum(),
                            near=(np.minimum(p, 1 - p) < 0.020001).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenovacohort.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
