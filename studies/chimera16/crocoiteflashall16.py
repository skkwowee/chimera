"""Estimate lines across all ten poses for each eligible update."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteflashnet16 import development, m, prepare, sample
from crocoiteonsetrays16 import cast

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoiteflashall-sight-local.npz"


def index(a):
    clocks, idx, g = np.unique(a["s"] * 128 + a["h"], return_index=True, return_inverse=True)
    return a["s"][idx], a["h"][idx], g


def main():
    d = development()[0]
    z = sample()
    b, r, u, a, arm = prepare(z)
    s, h, g = index(a)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    sub = dict(x=x[:, None], off=np.array([0]), r=z["r"][s], t=z["t"][s] + h, start=z["start"][s])
    rays = cast(d, sub, 0)
    np.testing.assert_array_equal(rays[g, a["u"], z["i"][s[g]], 0], a["line"])
    np.savez(FILE, s=s, h=h, rays=rays)
    cross = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    rows = []
    for v in np.unique(h):
        seen, veil = (rays[h == v] & cross[None, :, :, None]).sum((0, 1, 2))
        rows.append(dict(tick=v, n=(h == v).sum(), clear=seen, obscured=veil))
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashall.csv", index=False)


if __name__ == "__main__":
    main()
