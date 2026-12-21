"""Reachable destination features for all 10 players on regular pauses.

Project route lengths of 325, 625, 925 and 1250 units from each live
player. Use Cedarstart's six weightings of destination cells, including
no directional bias, velocity only, aim only, both, reversed both and
extra aim weight. All use the frozen focus and past two poses. The
local archive excludes any outcomes. No claim of intention or legal
traversal. Check equality with the prior ten-second CT subset.
"""

import numpy as np
from cedarstart16 import horizons
from history16 import OUT, development
from oaknet16 import read

FILE = OUT / "cedarpaths-local.npz"


def prepare(path=FILE):
    d, h = development()[:2]
    z = read()
    r = z["r"]
    data = dict(r=r, h=h[r, -2:], f=d.iloc[r].reset_index(drop=True), ct=z["live"], focus=z["focus"])
    x = horizons(data, path)
    assert np.isfinite(x).all() and not x[~z["live"]].any()
    assert x.min() >= 0 and x.max() <= 1.00001
    with np.load(OUT / "cedarstart-corridors-local.npz") as f:
        idx = np.searchsorted(r, f["r"])
        np.testing.assert_array_equal(r[idx], f["r"])
        np.testing.assert_allclose(x[idx, 5:], f["x"][:, 5:], atol=1e-6)
    print(x.shape, x.sum(), flush=True)


if __name__ == "__main__":
    prepare()
