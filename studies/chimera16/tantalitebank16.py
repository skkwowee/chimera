"""Tantalite. Sideways openings for each player at all development clocks.

Reuse Smithsonite's static collision and smoke checks. Store compact
distances in units for the moving rival. The last axes are left/right
relative to the fixed-to-moving bearing and fixed or moving player
shooting respectively. An unreachable line is encoded by 255. No
later event or future pose is used. Spectator geometry only.
"""

import time

import numpy as np
from smithsonitebank16 import OUT, A, B, development
from smithsonitebank16 import read as source
from smithsonitecue16 import survey

FILE = OUT / "tantalitebank-margins-local.npz"


def read():
    z = source()
    with np.load(FILE) as f:
        for k in ("tick", "age", "r"):
            np.testing.assert_array_equal(f[k], z[k])
        z["margin"] = f["margin"]
    return z


def main():
    z = source()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = z["sec"]
    start = time.monotonic()
    req = {k: z[k] for k in ("live", "x")}
    dist, _ = survey(req, frame)
    ans = dist[:, A, B].clip(max=255).astype("u1")
    valid = z["live"][:, A] & z["live"][:, B]
    assert np.isin(ans, [12, 32, 64, 128, 192, 255]).all()
    assert (ans[~valid] == 255).all()
    print(len(ans), valid.sum(), (ans != 255).sum(), round(time.monotonic() - start, 2), flush=True)
    np.savez_compressed(FILE, margin=ans, **{k: z[k] for k in ("tick", "age", "r")})


if __name__ == "__main__":
    main()
