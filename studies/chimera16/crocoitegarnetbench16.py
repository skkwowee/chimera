"""Paired series tests of roster pricing and first-duel pricing."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, development, sample, score, units
from crocoitegarnetprice16 import FILE


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        s = f["s"]
        y = f["y"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids), r, dict(all=s >= 0, first=f["first"], late=f["late"], clear=z["view"][s, 7].any((1, 2)))
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            odds = {k[len(key) :]: f[k] for k in f.files if k.startswith(key)}
            odds["mix"] = (odds["feed"] + odds["pair"]) * 0.5
            costs = {k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for k, v in odds.items()}
            for ref in ("feed", "pair", "role"):
                score(rows, d, plan, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetbench.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
