"""Pectolite. Read all ten active weapons at the last pose before a miss.
Cross-check slot order with health and ammo in the development sample.
"""

import numpy as np
from bustamitevalue16 import loadout
from jadeitevalue16 import weapons
from johannsenitenet16 import ROOT, development, e, m

FILE = ROOT / "pectolitekit-equipped-local.npz"


def main():
    r, t, u, x, age, *_ = e.readings()
    s = development()[0].iloc[r].reset_index(drop=True)
    starts = np.zeros_like(t)
    for (series, demo), ix in s.groupby(["series", "demo"]).indices.items():
        with np.load(m.OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            starts[ix] = f["rounds"][s["round"].to_numpy()[ix] - 1, 0]
    assert (t - age >= starts).all() and (age >= 0).all()
    z = dict(tick=t - age, start=starts, pos=x)
    stats, items = weapons(s, z)
    kit = loadout(z, stats, items).astype("f")
    print(kit.shape, kit.mean((0, 1)))
    np.savez(FILE, r=r, t=t, u=u, kit=kit)


if __name__ == "__main__":
    main()
