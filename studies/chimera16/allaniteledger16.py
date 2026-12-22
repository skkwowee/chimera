"""Allanite. Cache only fold-specific count conversion for local replay.

Recompute on every run and require equality when a prior file exists.
Forecast prices and pause-level information remain local. No held
observations are used in fitting. Development only.
"""

import numpy as np
from allanitescore16 import OUT, SPLIT, bank, prices

FILE = OUT / "allaniteledger-local.npz"


def cached(z, s):
    with np.load(FILE) as f:
        for k in ("r", "e", "clock"):
            np.testing.assert_array_equal(z["t"][k], f[k])
        return f["table_" + s], f["direct_" + s]


def main():
    z = bank()
    out = {k: z["t"][k] for k in ("r", "e", "clock")}
    for s in SPLIT:
        out["table_" + s], out["direct_" + s] = prices(z, s)
    if not FILE.exists():
        np.savez(FILE, **out)
    with np.load(FILE) as f:
        for k, v in out.items():
            np.testing.assert_array_equal(v, f[k])
    print("checked", FILE)


if __name__ == "__main__":
    main()
