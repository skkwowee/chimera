"""Whole-grid round Brier and population splits under the anchored branch values."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import data, folds, read, tests, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    z = read("price", path)
    live = read("data", weave)["rich"][: len(src), :2]
    np.testing.assert_array_equal(live, f["live"].reshape(-1, 2, 5).sum(2))
    rows = []
    for k, _, _ in folds(b, src):
        for mode in ["plain", "context"]:
            prefix = k + mode
            vals = {
                name[len(prefix) :]: ((p - z["y"]) ** 2)[:, None] for name, p in z.items() if name.startswith(prefix)
            }
            for scope, mask in [
                ("all", n["r"] >= 0),
                ("equal", live[:, 0] == live[:, 1]),
                ("unequal", live[:, 0] != live[:, 1]),
                ("multi", live.min(1) > 1),
                ("single", live.max(1) == 1),
            ]:
                compare(
                    rows,
                    d,
                    n["r"],
                    mask,
                    0,
                    scope,
                    k[:-1],
                    vals,
                    tests()
                    + [(tag, "tartan") for tag in ["joint", "ready", "readyret", "signal", "signalhalf", "shape"]],
                    [mode],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselyonround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
