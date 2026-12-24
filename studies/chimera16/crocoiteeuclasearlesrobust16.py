"""Series influence and calibration, excluding any per-match identifiers."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasewanelaw16 import OUT, losses


def main():
    b, d, src, n, f = data()
    z = read("bridge", path)
    direct = read("expand", path)
    obs = losses(f, 128)
    hit = np.eye(9)[obs @ np.array([3, 1])]
    ids, h, num = np.unique(n["r"], return_inverse=True, return_counts=True)
    series, g, size = np.unique(d.series.to_numpy()[ids], return_inverse=True, return_counts=True)
    rows = []
    for k, _, _ in folds(b, src):
        x = z[k + "diagonal"]
        for tag, ref in [
            ("cant", z[k + "cant"]),
            ("direct", direct[k + "expandedcorner"]),
            ("tartan", z[k + "tartan"]),
        ]:
            diff = ((x - hit) ** 2 - (ref - hit) ** 2).sum(1)
            contributions = np.bincount(g, np.bincount(h, diff) / num)
            leave = (contributions.sum() - contributions) / (len(ids) - size)
            print(k, tag, sum(contributions < 0), leave.min(), leave.max())
            for label, idx in [("all", np.arange(len(series))), ("drop5", np.argsort(contributions)[5:])]:
                rows.append(
                    dict(
                        split=k[:-1],
                        model=tag,
                        scope=label,
                        series=len(idx),
                        rounds=size[idx].sum(),
                        better=sum(contributions[idx] < 0),
                        change=contributions[idx].sum() / size[idx].sum(),
                        leave_min=leave.min(),
                        leave_max=leave.max(),
                    )
                )
        for tag, p in [("diagonal", x), ("direct", direct[k + "expandedcorner"]), ("cant", z[k + "cant"])]:
            confidence = 1 - p[:, 0]
            for j in range(5):
                take = np.minimum((confidence * 5).astype(int), 4) == j
                if not take.any():
                    continue
                w = 1 / num[h[take]]
                rows.append(
                    dict(
                        split=k[:-1],
                        model=tag,
                        scope="bin" + str(j),
                        rounds=len(np.unique(h[take])),
                        reads=take.sum(),
                        mean=np.average(confidence[take], weights=w),
                        observed=np.average(1 - hit[take, 0], weights=w),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesrobust.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
