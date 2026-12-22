"""Beryl. Current and projected visibility for both players on every edge.
Use the two frames at +48 and +64 after each development kill. Apply Quartz's
simultaneous wall-clipped motion and its reversal at the one-second pause.
Smokes, stance, aim and readiness stay fixed. No future pose enters.
"""

import numpy as np
from almandinebank16 import OUT, load
from dahliabank16 import K, V
from quartzcue16 import paths

BANK = OUT / "berylbank-local.npz"


def main():
    z, _ = load()
    a = np.flatnonzero(z["active"])
    frame = z["frame"].iloc[a].copy().reset_index(drop=True)
    frame["seconds"] = z["seconds"][a]
    pair = dict(frame=frame, h=a, risk=np.ones((len(a), 1), bool))
    data = paths(dict(grid=z["x"][:, [0, 0, 1, 1]]), pair)[:, 0]
    v = data[:, :, V, K].transpose(0, 2, 1, 3)
    live = z["live"][a]
    legal = live[:, V] & live[:, K]
    assert not v[~legal].any() and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1.00001
    raw = np.zeros((len(z["i"]), *v.shape[1:]), dtype="f")
    raw[a] = v
    print("lines", v[..., 0].sum((0, 1)), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            np.testing.assert_array_equal(f["edges"], raw)
    else:
        np.savez(BANK, kills=z["kills"], edges=raw)


if __name__ == "__main__":
    main()
