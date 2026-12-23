"""Decompose opposing-side cross terms within each map, equal rounds.
Separate map-level bias products from residual error covariance."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE, NET, OUT, development, models, pack, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q = a["q"]
        meta = d.iloc[z["r"][a["s"][q]]]
        weights = 1 / np.bincount(q)[q]
        maps = meta["map"].to_numpy()
        actual = a["actual"]
        for split in ("strict", "teams", "maps"):
            for mode, v in models(a, b, split + "_").items():
                loss = pack(a, v.mean(0)[:, 0])
                err = loss - actual
                left, right = err.reshape(-1, 2, 5).sum(2).T
                for name in np.unique(maps):
                    use = maps == name

                    def avg(x, use=use):
                        return np.average(x[use], weights=weights[use])

                    cross = -2 * avg(left * right)
                    bias = -2 * avg(left) * avg(right)
                    diag = avg((err**2).sum(1))
                    diff = avg((left - right) ** 2)
                    total = avg((left + right) ** 2)
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            map=name,
                            rounds=len(np.unique(q[use])),
                            actor=diag,
                            swing=diff,
                            volume=total,
                            across=cross,
                            bias=bias,
                            covariance=cross - bias,
                            within=diff - cross - diag,
                            forecast=avg(loss.sum(1)),
                            observed=avg(actual.sum(1)),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebalancemap.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
