"""Round-balanced reliability and tails on development rows only."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistvalue16 import FILE, OUT, SPLITS, load
from scipy.special import expit, logit


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    w = 1 / np.bincount(r)[r]
    y = b["win"].astype(float)
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            a = f[k + "anchor"]
            finish = expit(
                sum(logit(f[k + j].clip(1e-6, 1 - 1e-6)) for j in ("quarter", "sharp", "add_finish"))
                - 2 * logit(a.clip(1e-6, 1 - 1e-6))
            )
            for name, p in dict(anchor=a, finish=finish).items():
                bins = np.minimum((p * 10).astype(int), 9)
                gap = 0
                for j in range(10):
                    ix = bins == j
                    wt = w[ix]
                    rate = np.average(y[ix], weights=wt)
                    mean = np.average(p[ix], weights=wt)
                    gap += wt.sum() * abs(rate - mean)
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            bin=j,
                            n=ix.sum(),
                            round_mass=wt.sum(),
                            forecast=mean,
                            observed=rate,
                        )
                    )
                print(
                    split,
                    name,
                    gap / len(ids),
                    np.average((y - p) ** 2, weights=w),
                    np.average(np.where(y > 0, p, 1 - p) < 0.02, weights=w),
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemistreliability.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
