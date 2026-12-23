"""Compare grouped objectives and individual penalties at matched weight."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistgroup16 import FILE as GROUP
from crocoiteeuclaseduelistgroup16 import MODES
from crocoiteeuclaseduelistscore16 import FILE, GRID, NET, OUT, PRIOR, SPLITS, compare, development, sample


def forecasts(f, g, p, key):
    pp = {k: g[key + k][:, :3] for k in MODES}
    pp.update({k: f[key + k][:, :3] for k in ("one", "two", "four", "independent", "wrong")})
    pp["base"] = p[key + "base"][:, :3]
    return pp


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(PRIOR) as p, np.load(GROUP) as g:
        for split in SPLITS:
            pp = forecasts(f, g, p, split + "_")
            compare(
                rows,
                d,
                a,
                b,
                z,
                split,
                pp,
                dict(
                    one=list(MODES),
                    base=list(MODES),
                    two=["single2"],
                    four=["single4"],
                    trio=["rotated", "fan", "project"],
                ),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistcontrast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
