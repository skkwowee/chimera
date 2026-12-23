"""Round-weighted calibration and paired series intervals."""

import numpy as np
import pandas as pd
from crocoiteazuritecal16 import FILE, NEST, ROUTE, STREAM, development, sample
from crocoitebondscore16 import OUT, score, units


def bench(rows, d, r, split, scope, probs, y, ref):
    ids, q = np.unique(r, return_inverse=True)
    groups = units(dict(r=ids), q, {scope: q >= 0})
    w = 1 / np.bincount(q)[q] / len(ids)
    costs = {}
    for name, p in probs.items():
        assert ((p >= 0) & (p <= 1)).all()
        costs[name] = np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-9)), (p > 0.5) != y]
    start = len(rows)
    score(rows, d, groups, split, "calibration", costs, ["win", "log", "error"], ref)
    for row in rows[start:]:
        p = probs[row["design"].split("_vs_")[0]]
        row["bias"] = w @ (p - y)
        for bins in (5, 10, 20):
            row["ece" + str(bins)] = np.abs(
                np.bincount((p * bins).astype(int).clip(0, bins - 1), weights=w * (y - p))
            ).sum()


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NEST) as n, np.load(STREAM) as b, np.load(ROUTE) as f:
        s = a["s"]
        for obj in (n, b, f):
            np.testing.assert_array_equal(obj["s"], s)
        r = z["r"][s]
        y = f["y"][:, 4]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            probs = {k[len(key) :]: a[k] for k in a.files if k.startswith(key) and "coef" not in k}
            probs.update(direct=n[key + "direct"], path=b[key + "feed"], high=b[key + "high"])
            np.testing.assert_allclose(probs["pathfixed"], b[key + "online"], atol=2e-7)
            for scope, keep in (("all", s >= 0), ("first", f["first"]), ("close", abs(probs["path"] - 0.5) < 0.15)):
                select = {
                    k: v[keep]
                    for k, v in probs.items()
                    if scope == "all" or k in ("pathfixed", "pathfit", "pathscale", "path", "high", "directfit")
                }
                bench(rows, d, r[keep], split, scope, select, y[keep], "pathfixed")
            bench(rows, d, r, split, "all", probs, y, "path")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuritescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
