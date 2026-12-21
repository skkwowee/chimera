"""Pecan. Estimate uninterrupted lead before a player's next engagement.

All living slots at each regular preplant clock, development only.
Phase through tick 64 in priority order is dead, opposing gun HP in
either direction, fired, or none. This last class allows footsteps,
utility, enemy shots without damage and allied contact. Outcome uses
the first opposing gun HP exchange in ticks 65..320, dealt wins ties,
crossed with death by tick 320. No observation of either interval at
inference. Probe and site blocks use spectator geometry by the pause.
"""

import numpy as np
from history16 import OUT
from irokobank16 import BANK, K, V
from islegrid16 import I, J
from merantibank16 import FILE as MERANTI
from osierbank16 import FILE as OSIER
from wakenet16 import access

FILE = OUT / "pecanbank-local.npz"


def outcomes(t):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(ev[:, 0], [t["g"], t["g"] + 1])
    hit = np.full((len(lo), 10, 2), 999)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, amount = ev[l:h].T
        dt = tick - t["clock"][b]
        good = (
            (dt > 64) & (dt <= 320) & (kind == 0) & (amount > 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        )
        np.minimum.at(hit[b, :, 0], i[good], dt[good])
        np.minimum.at(hit[b, :, 1], j[good], dt[good])
    return hit


def main():
    np.testing.assert_array_equal(I, V)
    np.testing.assert_array_equal(J, K)
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "live", "g", "clock", "when")}

    def get(path, key):
        with np.load(path) as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            return f[key]

    lag = get(MERANTI, "lag")
    before = get(OSIER, "hit")
    hit = outcomes(t)
    np.testing.assert_array_equal(np.where(before <= 64, before, np.where(hit <= 192, hit, 999)), before)
    phase = np.select([lag <= 64, before.min(2) <= 64, t["when"] <= 64], [3, 2, 1], default=0)
    side = np.where(hit.min(2) == 999, 0, 1 + (hit[..., 1] < hit[..., 0]))
    outcome = side + 3 * ((lag <= 320) & (lag > 64))
    assert not ((outcome > 0) & ~t["live"]).any()
    u = get(OUT / "umberline-local.npz", "probe")
    v = get(OUT / "valeline-local.npz", "probe")
    angle = np.concatenate([u[:, :, [3, 4, 5, 6, 9, 10, 11, 12]], v[:, :, [1, 2, 3, 6, 10, 11, 12, 13]]], 2).astype("f")
    with np.load(OUT / "oakgrid-local.npz") as f:
        z = {k: f[k] for k in ("r", "focus", "live")}
    np.testing.assert_array_equal(z["r"], t["r"])
    np.testing.assert_array_equal(z["live"], t["live"])
    site = access(z, get(OUT / "wakeroute-local.npz", "dist"))
    print(angle.shape, site.shape, np.bincount((phase * 6 + outcome)[t["live"]], minlength=24).reshape(4, 6))
    np.savez(FILE, r=t["r"], hit=hit, phase=phase, outcome=outcome, angle=angle, site=site)


if __name__ == "__main__":
    main()
