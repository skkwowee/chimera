"""Post hoc sensitivity to global odds shifts. Development only.
A small fixed grid diagnoses underconfidence. No production selection."""

import numpy as np
import pandas as pd
from crocoiteagatestream16 import FILE, ROUTE, development, sample
from crocoitebondscore16 import OUT, score, units
from scipy.special import expit, logit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f:
        np.testing.assert_array_equal(a["s"], f["s"])
        r = z["r"][a["s"]]
        ids, ix = np.unique(r, return_inverse=True)
        y = f["y"][:, 4]
        groups = units(dict(r=ids), ix, dict(all=r >= 0))
        w = 1 / np.bincount(ix)[ix] / len(ids)
        for split in ("strict", "teams", "maps"):
            for mode in ("feed", "online", "high"):
                p = a[split + "_" + mode]
                candidates = dict(original=p)
                for slope in (0.9, 1.0, 1.1, 1.2):
                    for offset in (0, 0.06):
                        if slope == 1 and offset == 0:
                            continue
                        candidates[f"s{slope:.1f}_b{offset:.2f}"] = expit(
                            logit(p.clip(1e-8, 1 - 1e-8)) * slope + offset
                        )
                cost = {
                    k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8)), (v > 0.5) != y]
                    for k, v in candidates.items()
                }
                start = len(rows)
                score(rows, d, groups, split, mode, cost, ["win", "log", "error"], "original")
                for row in rows[start:]:
                    v = candidates[row["design"].split("_vs_")[0]]
                    row["ece10"] = np.abs(np.bincount((v * 10).astype(int).clip(0, 9), weights=(y - v) * w)).sum()
    pd.DataFrame(rows).to_csv(OUT / "crocoiteagatetemp.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
