"""Check residual loss forecasts alongside team and player costs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistscore16 import FILE, GRID, NET, OUT, SPLITS, compare, development, groups, sample, score
from crocoiteeuclaseechonet16 import FILE as ECHO
from crocoiteeuclaseechonet16 import MODES


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(ECHO) as p:
        actors, _ = groups(a, b, z)
        for split in SPLITS:
            key = split + "_"
            pp = {k: p[key + k][:, :3] for k in MODES}
            pp["one"] = f[key + "one"][:, :3]
            compare(rows, d, a, b, z, split, pp, dict(one=list(MODES)))
            costs = {k: ((p[key + k][:, 3] - p["rest"]) ** 2)[:, None] for k in MODES}
            costs["zero"] = p["rest"][:, None] ** 2
            score(rows, d, actors, split, "residual", costs, ["other"], "zero")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechoscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
