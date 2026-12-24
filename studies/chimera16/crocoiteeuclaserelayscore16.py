"""First-contact results under matched ridge-to-training-weight ratios."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import OUT, SPLITS, panel, quiver, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("weight")) as a, np.load(quiver("land")) as n:
        r = n["r"][a["h"]]
        for split in SPLITS:
            k = split + "_"
            for pen in (10, 40, 100):
                vals = {
                    key[len(k) : -len(str(pen))]: ((a[key] - a["y"]) ** 2)[:, None]
                    for key in a
                    if key.startswith(k) and key.endswith("cover" + str(pen))
                }
                for tag in ("pool", "opening", "balanced", "second"):
                    for name in ("roster", "range"):
                        key = tag + "_" + name
                        vals[key] = ((a[k + key + str(pen)] - a["y"]) ** 2)[:, None]
                tests = [(tag, "pool_cover") for tag in vals if tag != "pool_cover"] + [
                    ("same_cover", "opening_cover"),
                    ("balanced_cover", "first_cover"),
                    ("second_cover", "first_cover"),
                ]
                compare(rows, d, r, np.ones(len(r), bool), pen, "opening", split, vals, tests, ["win"])
    df = pd.DataFrame(rows).rename(columns={"lag": "penalty"})
    df.to_csv(OUT / "crocoiteeuclaserelayscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
