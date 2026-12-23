"""Evaluate event timing and intermediate targets in common risk sets."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasepathcast16 import FILE as CAST
from crocoiteeuclasepathnet16 import FILE as NET
from crocoiteeuclasepathnet16 import development, sample
from crocoitespodumenelead16 import NAMES


def assess(rows, d, z, a, name):
    q, s, y = a["q"], a["s"], a["y"]
    masks = dict(
        all=q >= 0, blind=a["blind"], exposed=~a["blind"], steps=a["step"] & a["blind"], gun=a["gun"] & a["blind"]
    )
    if "blocked" in a:
        masks["blocked"] = a["blocked"]
    groups = units(dict(r=z["r"][s]), q, masks)
    for split in ("strict", "teams", "maps"):
        key = split + "_"
        costs = {k[len(key) :]: (a[k].astype(float) - y) ** 2 for k in a.files if k.startswith(key)}
        score(rows, d, groups, split, name, {k: p[:, :2] for k, p in costs.items()}, NAMES[:2], "full")
        score(rows, d, groups, split, name, {k: p[:, 2:] for k, p in costs.items() if k != "direct"}, NAMES[2:], "full")


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(CAST) as b:
        for k in ("s", "q", "j", "u", "y"):
            np.testing.assert_array_equal(a[k], b[k])
        assess(rows, d, z, a, "raw")
        assess(rows, d, z, b, "wall")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
