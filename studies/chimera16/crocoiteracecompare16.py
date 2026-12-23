"""Defender pressure vs matched carrier-only competing paths."""

import numpy as np
import pandas as pd
from crocoiteracefire16 import FILE as FIRE
from crocoiteracenet16 import FILE, development, labels, sample, setup
from crocoiteracescore16 import curves, evaluate, m


def main():
    d = development()[0]
    z = sample()
    b, units, _, lag = setup(z)
    t = labels(d, z, b, lag)
    rows = []
    with np.load(FILE) as f, np.load(FIRE) as fire:
        for split in ("strict", "teams", "maps"):
            bank = curves(fire, b, split)
            old = curves(f, b, split)
            bank.update(base=old["base"], carrier=old["full"])
            evaluate(rows, d, b, units, split, t, bank)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
