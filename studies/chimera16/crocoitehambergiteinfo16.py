"""Information channels versus the self and teammate baseline."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitehambergitelocal16 import FILE, NAMES, development, sample


def loss(y, p):
    e = p.astype(float) - y
    return np.c_[(e[:, :, 0] ** 2).mean(1), e[:, :, 1:].mean(1) ** 2]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        q = a["q"]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, unseen=~a["told"], no_self=~a["own"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: loss(a["y"], a[k]) for k in a.files if k.startswith(key)}
            score(rows, d, groups, split, "self", pp, NAMES, "self")
            score(
                rows,
                d,
                groups,
                split,
                "sound",
                {k: pp[k] for k in ("sound", "combined", "wrong", "no_opener", "stale", "shot", "step")},
                NAMES,
                "sound",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergiteinfo.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
