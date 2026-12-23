"""Orthogonal Brier decomposition into report mean and slot deviations.
Applicable only within the declared eligible ally set."""

import numpy as np
import pandas as pd
from crocoitepivotscore16 import curves, m, score
from crocoitepivottransfer16 import FILE, development, prepare, responses, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, _ = prepare(z)
    y = np.isfinite(responses(z, b, r, u)[0]).astype(float)
    n = np.bincount(r, minlength=len(b["r"]))

    def avg(v):
        return np.bincount(r, weights=v, minlength=len(n)) / n.clip(1)

    def scope(mask):
        return b["r"][mask], lambda v: v[mask]

    units = {"all": scope(n > 0), "multi": scope(n >= 2)}
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            loss = {}
            for k, p in bank.items():
                err = p - y
                center = avg(err)
                spread = avg((err - center[r]) ** 2)
                total = avg(err**2)
                np.testing.assert_allclose(total, center**2 + spread, atol=1e-10)
                loss[k] = np.c_[total, center**2, spread]
            score(rows, d, units, split, "decomposition", loss, ["brier", "mean", "within"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotwithin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
