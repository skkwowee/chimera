"""Role-stratified camera and combat tests. All reductions first
average players within an opening, then average openings."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitehambergitenet16 import FILE, development, sample

NAMES = ["first", "direction", "half", "kill", "lost", "safe"]


def loss(y, p):
    e = p.astype(float) - y
    return np.c_[
        (e[:, :, 3] ** 2).mean(1), (e[:, 0, 3] - e[:, 1, 3]) ** 2, (e[:, :, 1] ** 2).mean(1), e[:, :, 4:].mean(1) ** 2
    ]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        q = a["q"]
        same = a["same"]
        masks = dict(all=q >= 0, bereaved=~same, ally=same & (a["u"] != a["killer"]), unseen=~same & ~a["told"])
        groups = units(dict(r=z["r"][s]), q, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: loss(a["y"], a[k]) for k in a.files if k.startswith(key)}
            for ref, names in (
                ("killer", ["killer", "base", "shot", "dead", "swap", "death", "own", "team", "killshot", "both"]),
                ("both", ["both", "bothshot", "deadshot", "teamdead", "dead", "base"]),
                ("base", ["base", "ally", "enemy", "dead", "shot", "team", "own"]),
            ):
                score(rows, d, groups, split, ref, {k: pp[k] for k in names}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
