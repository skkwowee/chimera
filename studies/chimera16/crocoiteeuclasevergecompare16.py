"""Compare nested update rules against the full-exponent and direct references."""

import numpy as np
import pandas as pd
from crocoiteeuclasevergescore16 import OUT, SPLITS, learned, load, losses, masks, path, score, store, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("gate")) as g, np.load(store("fit")) as f:
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                groups = units(dict(r=ids), r, masks(a, g, k, h))
                pred = learned(f, g, k)
                values = {
                    j: losses(b["win"], v) for j, v in pred.items() if j in ("base", "hp", "full", "half") or "_" in j
                }
                for target in ("full", "dosemotion_direct20"):
                    score(
                        rows,
                        d,
                        groups if target == "full" else {"all": groups["all"]},
                        split,
                        str(h),
                        values,
                        ["win", "log"],
                        target,
                    )
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
