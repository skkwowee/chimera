"""Retrospective audit of competing targets using only current inputs
for the subgroup masks. Do not show opponent features in player advice."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import score
from crocoiteeuclasespinelproxy16 import FILE as PROXY
from crocoiteeuclasespinelproxy16 import load
from crocoiteeuclasespinelrich16 import ANGLE, EXTRA, FILE, MODES, OUT, SPLITS
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ANGLE) as a, np.load(EXTRA) as e, np.load(PROXY) as f:
        y = a["delayed"]
        base = a["eligible"]
        focus = e["joint"][:, :, :, 6] >= np.exp(-1)
        n, i, k = f["n"], f["i"], f["k"]
        g = f["now"]
        impending = np.zeros_like(y)
        impending[n, i, k] = (g[:, 0] == 0) & (g[:, 1] > 0) & (g[:, 2] > 0) & (g[:, 13] == 0) & (g[:, 14] == 0)
        masks = dict(
            other=focus & base,
            approach=impending & base,
            overlap=focus & impending & base,
            alone=~focus & impending & base,
        )
    plans = units(dict(r=ids), r, {name: mask.any((1, 2)) for name, mask in masks.items()})
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            risk = {mode: a[split + "_" + mode + "_aux"].astype(float) for mode in MODES}
            for name, mask in masks.items():
                if split == "strict":
                    print(name, mask.sum(), y[mask].sum(), len(np.unique(r[mask.any((1, 2))])))
                val = {
                    k: np.c_[(((p - y) ** 2) * mask).sum((1, 2)), ((p - y) * mask).sum((1, 2))] for k, p in risk.items()
                }
                score(rows, d, {name: plans[name]}, split, "competing", val, ["brier", "bias"], "pad")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespinelslice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
