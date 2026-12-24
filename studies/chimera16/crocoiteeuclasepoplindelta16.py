"""Add only the forecast change from projecting motion. Preserve other incumbent signals."""

import numpy as np
import pandas as pd
from crocoiteeuclasepoplinfit16 import data, folds, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def candidates(z, k):
    base = z[k + "warp"]
    yield "warp", base
    for name in ["damage", "death"]:
        for mode in ["side", "resource"]:
            tag = k + name + mode
            delta = z[tag + "linedrift"] - z[tag + "now"]
            for scale in [0.5, 1, 2]:
                yield name + mode + str(scale), (base + scale * delta).clip(0, 1)


def main():
    b, d, src, n, f, *_ = data()
    z = read("value", store)
    rows = []
    for k, _, _ in folds(b, src):
        p = dict(candidates(z, k))
        vals = {name: ((q - z["y"]) ** 2)[:, None] for name, q in p.items()}
        tests = [(tag, "warp") for tag in p if tag != "warp"]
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplindelta.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
