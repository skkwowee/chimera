"""Compare calibration before and after integrating the combat forecast."""

import numpy as np
import pandas as pd
from crocoiteazuriteintegrate16 import CAL, FILE, ROUTE, STREAM, development, sample
from crocoiteazuritescore16 import OUT, bench


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(CAL) as c, np.load(STREAM) as b, np.load(ROUTE) as f:
        s = a["s"]
        for obj in (c, b, f):
            np.testing.assert_array_equal(obj["s"], s)
        r = z["r"][s]
        y = f["y"][:, 4]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            probs = {k[len(key) :]: a[k] for k in a.files if k.startswith(key) and "coef" not in k}
            probs.update(
                after=c[key + "pathfit"], original=b[key + "feed"], online=b[key + "online"], strong=b[key + "high"]
            )
            for scope, keep in (
                ("all", s >= 0),
                ("first", f["first"]),
                ("thin", np.minimum(f["live"][:, :5].sum(1), f["live"][:, 5:].sum(1)) == 1),
            ):
                select = {
                    k: v[keep]
                    for k, v in probs.items()
                    if scope == "all" or k in ("fit", "after", "original", "online", "transfer")
                }
                bench(rows, d, r[keep], split, scope, select, y[keep], "fit")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuritecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
