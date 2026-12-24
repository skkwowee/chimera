"""Round outcomes using reconciled forecasts and fixed side prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, compare, data, folds, read, store, tests


def main():
    b, d, src, n, f = data()
    z = read("value", store)
    rows = []
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: ((p - z["y"]) ** 2)[:, None] for key, p in z.items() if key.startswith(k)}
        choices = []
        for name in ["plain", "return"]:
            choices.extend((name + tag, "warp") for tag in ["actor", "victim", "avg", "log"])
            choices.extend((name + x, name + y) for x, y in tests() if "target" not in x + y)
        choices.extend(("return" + tag, "plain" + tag) for tag in ["actor", "victim", "avg", "log"])
        for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, choices, ["win"])
            ids, rev, count = np.unique(n["r"][mask], return_inverse=True, return_counts=True)
            _, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
            for line, (one, two) in zip(rows[-len(choices) :], choices, strict=True):
                diff = np.bincount(rev, (vals[one] - vals[two])[mask, 0]) / count
                leave = (diff.sum() - np.bincount(group, diff)) / (len(ids) - np.bincount(group))
                line.update(minomit=leave.min(), maxomit=leave.max(), better=sum(np.bincount(group, diff) < 0))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicoround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
