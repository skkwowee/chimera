"""Add only the forecast change from projecting motion. Preserve other incumbent signals."""

import numpy as np
import pandas as pd
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityfan16 import store as dimity
from crocoiteeuclasepoplinfit16 import folds, read
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    z = read("price", dimity)
    rows = []
    for k, _, _ in folds(b, src):
        p = {key[len(k) :]: q for key, q in z.items() if key.startswith(k)}
        vals = {name: ((q - z["y"]) ** 2)[:, None] for name, q in p.items()}
        tests = [(tag, "warp") for tag in p if tag not in ["warp", "now"]] + [
            ("source", "shape"),
            ("target", "shape"),
            ("source", "target"),
            ("joint", "source"),
            ("joint", "target"),
            ("apart", "joint"),
            ("held", "joint"),
            ("held", "fixed"),
            ("held", "back"),
            ("cross", "joint"),
            ("cross", "held"),
        ]
        for scope, mask in [
            ("all", n["r"] >= 0),
            ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1),
            ("early", n["age"] < 640),
            ("late", n["age"] >= 640),
        ]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
            ids, rev, count = np.unique(n["r"][mask], return_inverse=True, return_counts=True)
            _, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
            for line, (one, two) in zip(rows[-len(tests) :], tests, strict=True):
                diff = np.bincount(rev, (vals[one] - vals[two])[mask, 0]) / count
                leave = (diff.sum() - np.bincount(group, diff)) / (len(ids) - np.bincount(group))
                line.update(minomit=leave.min(), maxomit=leave.max(), better=sum(np.bincount(group, diff) < 0))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedimityround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
