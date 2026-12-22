"""Kyanite. Objective state at the injury and a clock for later plants.

Spectator only. Grovebomb inventory ends at impact, 16 ticks before
the decision. Its matched inventory requires impact-time support on
both sides. Keep unmatched injuries with an explicit missing flag.
No reconstruction from subsequent pickups or a completed plant.
Final plant time is a label only. Include pauses already postplant
in the first bin and report still-preplant evaluation separately.
"""

import numpy as np
import pandas as pd
from jasperbank16 import OUT
from jasperbank16 import load as source
from jaspergate16 import SPLITS
from jaspergate16 import path as first
from jasperprice16 import joint
from jasperprice16 import read as pred
from refugegrid16 import read

BANK = OUT / "kyanitebomb-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    b = read()

    def match(data):
        index = pd.MultiIndex.from_arrays([data["r"], data["tick"], data["j"]])
        assert index.is_unique
        return index.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]]))

    idx = match(b)
    assert idx.min() >= 0
    dt = b["plant"][idx] - z["tick"] - 16
    code = np.searchsorted([128, 512, 1280], dt)
    with np.load(OUT / "deltagrid-local.npz") as t, np.load(OUT / "grovebomb-local.npz") as h:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(h[k], t[k])
        a = match(t)
        ok = a >= 0
        np.testing.assert_array_equal(t["i"][a[ok]], z["ten_k"][ok])
        np.testing.assert_array_equal(t["live"][a[ok]], z["ten_live"][ok])
        inventory = np.zeros((*z["ten_live"].shape, 4), "f")
        for j, k in enumerate(("carry", "zone", "active", "old")):
            inventory[ok, :, j] = h[k][a[ok]]
    out = {k: z[k] for k in ("r", "tick", "v")}
    post = z["cost"][:, 9] > 0
    own = np.arange(10)[None, :] // 5 == z["side"][:, None]
    end = (z["holding"] & own).sum(1) * 6 + (z["holding"] & ~own).sum(1)
    print("clock", np.bincount(code), np.sum(post), np.sum(post != (dt <= 0)), ok.sum(), inventory.sum((0, 1)))
    out.update(inventory=inventory, matched=ok, post=post, planted=code, end=end)
    for s in SPLITS:
        out["branch_" + s] = joint(z, pred(z, first(s, "both")))[0].astype("f")
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for k, a in out.items():
                np.testing.assert_array_equal(a, f[k])
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
