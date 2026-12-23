"""Sensitivity of player marginal calibration to accumulated hazard rescaling."""

import numpy as np
import pandas as pd
from crocoiteeuclasenovascore16 import OUT, SPLITS, load, losses, path, score, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    q, p = np.where(b["alive"])
    groups = units(dict(r=ids), r[q], dict(all=q >= 0))
    y = b["y"][q, p].any(1).astype(float)
    rows = []
    for mode in ("base", "full", "sight"):
        with np.load(path("law" + mode)) as f:
            for split in SPLITS:
                v = f[split + "_raw"][q, p]
                costs = {}
                for name, factor in dict(
                    raw=1, lower=0.9, small=1.05, raise10=1.1, raise20=1.2, weak=1 + 0.1 * (1 - v), strong=1 + 0.1 * v
                ).items():
                    pred = 1 - (1 - v) ** factor
                    costs[name] = losses(y, pred)
                score(rows, d, groups, split, mode, costs, ["death", "log"], "raw")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenovascale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
