"""Map observed plant coordinates to a local site index for scoring."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoitejasperprice16 import ROOT, ROUTE, development, sample
from grovegrid16 import routes

FILE = ROOT / "crocoitecorallabels-local.npz"


def main():
    d = development()[0]
    z = sample()
    with np.load(OUT / "fuseclock-local.npz") as f, np.load(ROUTE) as a:
        s = a["s"]
        r = f["r"]
        dest = routes(d, r, f["bomb"][:, None, None, :])[:, 0, 0]
        key = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        assert len(np.unique(key[r])) == len(r)
        slot = np.full(len(d), 2)
        slot[key[r]] = dest.argmin(1)
        y = slot[key[z["r"][s]]]
        print(np.bincount(y), a["y"].sum(0))
        np.testing.assert_array_equal(y != 2, a["y"][:, 3])
        lag = np.full(len(d), np.nan)
        lag[key[r]] = f["tick"]
        print(np.percentile(abs(lag[key[z["r"][s]]] - z["plant"][s])[y != 2], [0, 50, 100]))
        np.savez(FILE, s=s, site=y)


if __name__ == "__main__":
    main()
