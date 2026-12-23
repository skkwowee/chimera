"""Landmark-weighted frequency diagnostics and equal-width calibration bins."""

import numpy as np
import pandas as pd
from crocoiteeuclasehelixproject16 import FILE as PROJECT
from crocoiteeuclasehelixscore16 import BOARD, LAW, OUT, PATH, SPLITS, load


def main():
    rows = []
    b, z, _, _ = load()
    y = b["y"].any(2)
    truth = np.c_[
        np.eye(3)[y.sum(1).clip(max=2)],
        y[:, :5].any(1) & y[:, 5:].any(1),
        b["lag"][np.arange(len(y)), b["killer"], None] <= np.arange(32, 129, 32),
        b["win"],
    ]
    with np.load(LAW) as a, np.load(PATH) as f, np.load(PROJECT) as g, np.load(BOARD) as c:
        for split in SPLITS:
            key = split + "_"
            for mode, x in dict(clock=a[key + "clock"], shift=f[key + "shift"], project=g[key + "project"]).items():
                pp = np.c_[x[:, 31:39], (x[:, 10:21] * c[key + "base_table"]).sum(1)]
                for k, name in enumerate(("none", "one", "multiple", "both", "half", "second", "later", "full", "win")):
                    p = pp[:, k]
                    obs = truth[:, k]
                    for j in range(-1, 10):
                        ix = p >= 0 if j == -1 else (p * 10).astype(int).clip(0, 9) == j
                        if ix.any():
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    endpoint=name,
                                    bin=j,
                                    n=ix.sum(),
                                    forecast=p[ix].mean(),
                                    observed=obs[ix].mean(),
                                    hits=obs[ix].sum(),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehelixcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
