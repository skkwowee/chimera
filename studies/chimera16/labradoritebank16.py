"""Labradorite. Replay friendly gun, step and injury windows.

Only friendly firearm discharges, steps and received firearm HP.
Do not expose the damage source or private opponent positions.
Four 8-tick bins ending with the forecast tick. All helper flags
checked against the older Garnet aggregate.
"""

import numpy as np
from kyanitebank16 import OUT
from kyanitebank16 import load as source

BANK = OUT / "labradoritebank-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "age", "v"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    cnt = hi - lo
    a = np.repeat(np.arange(len(lo)), cnt)
    rows = events[np.arange(len(a)) + (lo - cnt.cumsum() + cnt)[a]]
    dt = z["age"][a] + z["tick"][a] - rows[:, 1]
    keep = (dt >= 0) & (dt < 32)
    i, j, gun, kind, amt = rows[keep, 2:].T
    a = a[keep]
    bin_id = dt[keep] // 8
    out = np.zeros((len(lo), 5, 3, 4), "f")
    for c, (actor, ok) in enumerate(
        [(i, (kind == 2) & (gun == 1)), (i, kind == 3), (j, (kind == 0) & (gun == 1) & (amt > 0))]
    ):
        h = ok & (actor >= 0) & (actor // 5 == z["side"][a])
        np.add.at(out, (a[h], actor[h] % 5, c, bin_id[h]), 1)
    for k in range(2):
        np.testing.assert_array_equal(out[:, :, k].any(2)[z["live"]], z["flags"][:, :, 1 - k][z["live"]] > 0)
    cache = {k: z[k] for k in ("r", "age", "tick", "v")}
    cache.update(pulses=out)
    print(out.sum((0, 1)))
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(cache)
            for k, a in cache.items():
                np.testing.assert_array_equal(f[k], a)
    else:
        np.savez(BANK, **cache)


if __name__ == "__main__":
    main()
