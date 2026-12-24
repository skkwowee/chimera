"""Allocate forecast loss changes, averaging over all orders of updating the three groups."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    p = read("credit", store)
    quiet = (o["x"][:, 2, :, 0] == o["x"][:, -1, :, 0]).all(1)
    for k, _, _ in folds(b, o["src"]):
        err = {key[len(k) :]: (val - o["win"]) ** 2 for key, val in p.items() if key.startswith(k)}
        result = {}
        for name, bit in [("shooter", 1), ("victimteam", 2), ("shooterteam", 4)]:
            delta = np.zeros(len(o["r"]))
            for m in range(8):
                if m & bit:
                    continue
                weight = 1 / 6 if m.bit_count() == 1 else 1 / 3
                delta += weight * (err[str(m + bit)] - err[str(m)])
            result[name] = delta[:, None]
        total = err["7"] - err["0"]
        np.testing.assert_allclose(sum(result.values())[:, 0], total, atol=1e-10)
        result["total"] = total[:, None]
        for tag in ["incoming", "clear", "visible", "obscured"]:
            result[tag] = ((err[tag] - err["0"] + err["7"] - err["except" + tag]) / 2)[:, None]
        tests = [(name, "zero") for name in result]
        result["zero"] = np.zeros_like(result["total"])
        for lag in [8, 16, 24, 32, 48, 64]:
            mask = (o["lag"] == lag) & o["core"]
            for scope, sel in dict(all=mask, quiet=mask & quiet).items():
                compare(rows, d, o["r"], sel, lag, scope, k[:-1], result, tests, ["loss_change"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespooldivide.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
