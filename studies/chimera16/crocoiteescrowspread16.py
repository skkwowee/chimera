"""Is independent survival too narrow or too broad? Compare implied
margin variance with observed squared error, averaging within round."""

import numpy as np
import pandas as pd
from crocoiteescrowvalue16 import FILE, OUT, development, distribution, g, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, h, q, v = [f[k] for k in ("s", "h", "q", "v")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def pack(p):
            result = np.zeros((len(s), 10))
            result[q, v] = p[:, 0]
            return result

        truth = pack(f["y"])
        margin = truth @ sign
        actual = (margin == 0).astype(float)
        both = (truth[:, :5].sum(1) > 0) & (truth[:, 5:].sum(1) > 0)
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = pack(f[split + "_full"])
            pmf = distribution(p)
            joint = (1 - np.prod(1 - p[:, :5], axis=1)) * (1 - np.prod(1 - p[:, 5:], axis=1))
            pred = np.c_[np.sum(p * (1 - p), axis=1), pmf[:, 5], joint]
            measured = np.c_[(margin - p @ sign) ** 2, actual, both]
            score(
                rows,
                d,
                plan,
                split,
                "spread",
                dict(predicted=pred, observed=measured),
                ["variance", "even", "both"],
                "observed",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowspread.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
