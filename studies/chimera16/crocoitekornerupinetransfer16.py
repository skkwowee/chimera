"""Does a forecast of access to the old location stand in for
access to the real opponent? Both heads use identical inputs."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekornerupinehandoff16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q = a["q"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, new=~a["initial"], owner=a["initial"]))
        for split in ("strict", "teams", "maps"):
            for model in ("solo", "full", "base"):
                p = a[split + "_" + model].astype(float)
                y = a["y"][:, 5]
                options = dict(actual=p[:, 5], fixed=p[:, 0], mean=(p[:, 0] + p[:, 5]) / 2)
                cost = {k: np.c_[(v - y) ** 2, v - y] for k, v in options.items()}
                score(rows, d, groups, split, model, cost, ["access", "bias"], "actual")
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupinetransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
