"""Perovskite. First shot after a kill pause, even if nobody fires.

Find the first action over 5 s. If it includes a gun report from a
single player assign the initiative to them. Two simultaneous shooters,
prior opposing HP loss or death without a shot, and inactivity all
resolve to no unique starter. Keep the original clock on every outcome.
History flags use only events through the pause. Development only.
"""

import numpy as np
from cerussitephase16 import flow
from lazulitescore16 import OUT, setup

FILE = OUT / "perovskitebank-labels-local.npz"
BINS = (7, 31, 63, 127, 320)


def build():
    z, b, u, _, use = setup()
    r = z["r"][u].astype("i8")
    t = z["tick"][u].astype("i8")
    with np.load(OUT / "popfire-local.npz") as f:
        rounds, tick, s, v, gun, kind, hp = f["events"].astype("i8").T
    select = (gun == 1) & (kind == 2) & (s >= 0)
    assert s[select].max() < 10 and tick.max() < 10**7
    clock = (10 * r[:, None] + np.arange(10)) * 10**7 + t[:, None]
    fire = np.sort((rounds[select] * 10 + s[select]) * 10**7 + tick[select])
    ix = fire.searchsorted(clock, side="right")
    age = (clock - np.r_[-(10**16), fire][ix]).clip(0, 999)
    first = (np.r_[fire, 10**16][ix] - clock).clip(0, 999)
    assert (first.min(1).clip(max=320) >= b["action"].clip(max=320)).all()
    start = (first == b["action"][:, None]) & (first <= 320)
    starter = start & (start.sum(1, keepdims=True) == 1)
    print("posthumous", (starter & ~b["live"]).sum(), "tied", (start.sum(1) > 1).sum())
    assert not (starter & ~b["live"]).any()
    hit = flow(b)["hit"].reshape(-1, 10, 5).any(2)
    kill = b["y"][..., 0].reshape(-1, 10, 5).any(2)
    for name, mask in [
        ("all", use["all"]),
        ("first", use["first"]),
        ("lull", age.min(1) >= 16),
        ("clear", age.min(1) >= 32),
    ]:
        print(
            name,
            mask.sum(),
            "starter/hit/kill/quiet/quiet kill",
            *[
                a[mask].sum()
                for a in (
                    starter,
                    starter & hit,
                    starter & kill,
                    starter & (first >= 64),
                    starter & kill & (first >= 64),
                )
            ],
        )
    return dict(u=u, starter=starter, age=age.astype("i2"), first=first.astype("i2"))


def read(b):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(b["u"], f["u"])
        return dict(f)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
