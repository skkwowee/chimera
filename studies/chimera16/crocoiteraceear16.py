"""Matched-width edge controls. Split what happens to the duel and the other live players."""

import numpy as np
import pandas as pd
from crocoiteracehear16 import FILE
from crocoiteracelaw16 import BITS, MARGIN, development, sample, setup, truth
from crocoiteracescore16 import curves, m, score


def main():
    z = sample()
    d = development()[0]
    b, units, _, lag = setup(z)
    live, t = truth(z, b, lag)
    dead = BITS[t]
    obs = np.eye(11)[MARGIN[t].astype(int) + 5]
    outside = live & (np.arange(10) != b["i"][:, None]) & (np.arange(10) != b["j"][:, None])
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            law = {}
            for k, p in bank.items():
                err = (p[:, 11:21] - dead) ** 2
                law[k] = np.c_[
                    p[:, -1],
                    ((p[:, :11] - obs) ** 2).sum(1),
                    (err * (live & ~outside)).sum(1) / 2,
                    (err * outside).sum(1) / outside.sum(1).clip(1),
                ]
            score(rows, d, units, split, "demo", law, ["joint", "margin", "actors", "outside"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteraceear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
