"""Adamite. Substitute end-of-tick weapon estimates for the last pose.
All clocks use their original positional sample. Recompute projected
support under each equipment assumption. Timer updates only readiness
given the previous loaded flag. Stock updates only the ammo channel.
Actor and others update disjoint subsets. Wrong borrows all equipment
channels from a living teammate. Delays are telemetry proxies.
"""

import numpy as np
from adamitekit16 import FILE as NOW
from adamitenet16 import ROOT, add, align, equipment, pairs, proxy, rotate, study

FILE = ROOT / "adamitenow-update-local.npz"


def current(z):
    with np.load(NOW) as f:
        ix = align(f, z)
        stats = f["stats"][ix]
        kit = f["kit"][ix]
    ammo = np.nan_to_num(stats[:, :, 8])
    wait = np.maximum(
        np.nan_to_num(stats[:, :, 3] / 2 - 64 * stats[:, :, 0]), 64 * np.nan_to_num(stats[:, :, 4] - stats[:, :, 0])
    ).clip(0, 128)
    assert np.isfinite(kit).all()
    np.testing.assert_allclose(kit[:, :, 5], kit[:, :, 4] * np.exp(-wait / 10), atol=1e-6)
    return kit, ammo, wait, stats


def designs(inputs, z):
    base = equipment(inputs, z)("ready")
    old, prior = proxy(z)("old")
    kit, ammo, wait, _ = current(z)
    code = rotate(z["live"])
    actor = np.arange(10) == z["u"][:, None]

    def make(name):
        if name == "old":
            v, w = old, prior
        elif name == "stock":
            v, w = old, ammo
        elif name == "timer":
            v, w = old.copy(), prior
            v[:, :, 5] = v[:, :, 4] * np.exp(-wait / 10)
        elif name == "wrong":
            v = kit[np.arange(len(kit))[:, None], code]
            w = np.take_along_axis(ammo, code, 1)
        elif name in ("actor", "others"):
            select = actor if name == "actor" else ~actor
            v = np.where(select[:, :, None], kit, old)
            w = np.where(select, ammo, prior)
        else:
            v, w = kit, ammo
        return add(pairs(base, v, w), z)

    return make


if __name__ == "__main__":
    study(FILE, designs, ("old", "now", "stock", "timer", "actor", "others", "wrong"), ("old", "now", "timer"))
