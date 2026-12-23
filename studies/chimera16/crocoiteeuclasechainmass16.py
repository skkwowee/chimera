"""Competing shares of current HP. Cap logged damage chronologically and
place unmatched or inactive sources into a separate residual bucket."""

import itertools

import numpy as np
from crocoiteeuclasechainnet16 import GRID, OUT, ROOT, sample
from crocoitephenakiteroll16 import RAW

FILE = ROOT / "crocoiteeuclasechainmass-local.npz"


def main():
    z = sample()
    with np.load(GRID) as a, np.load(RAW) as b, np.load(OUT / "popfire-local.npz") as f:
        q, j, u, v, s = a["q"], a["j"], a["u"], a["v"], a["s"]
        hp = b["x"][q[:, None], 4 * j[:, None] + np.array([0, 2, 4, 8]), u[:, None], 5]
        rnd, t, src, dst, gun, kind, amt = f["events"].T
        live = a["live"]
        lag = a["kill"]
        pair = a["pair"]
        truth = a["y"]
    clock = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + z["t"][s[q]] + 32 * (j + 1)
    ix = np.flatnonzero((dst >= 0) & (kind == 0) & (amt > 0))
    keys = (rnd[ix].astype(np.int64) * 100 + dst[ix]) * 10**7 + t[ix]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    ix = ix[order]
    mass = np.zeros((len(q), 6, 4), "f")
    endpoints = [0, 16, 32, 64]
    for k, (start, end) in enumerate(itertools.pairwise(endpoints)):
        lo = np.searchsorted(keys, clock + start, "right")
        hi = np.searchsorted(keys, clock + end, "right")
        left = hp[:, k] - hp[:, k + 1]
        assert np.all(left >= 0)
        for h in range((hi - lo).max()):
            i = np.flatnonzero((lo + h < hi) & (left > 0))
            event = ix[lo[i] + h]
            amount = np.minimum(left[i], amt[event])
            active = (v[i] == src[event, None]) & live[i]
            slot = np.where(active.any(1), active.argmax(1), 5)
            mass[i, slot, k] += amount
            mass[i, slot, 3] += amount * (keys[lo[i] + h] > clock[i] + lag[i])
            left[i] -= amount
        mass[:, 5, k] += left
    print(mass.sum((0, 1)), mass[:, 5, :].sum(0))
    mass /= hp[:, 0, None, None]
    total = mass[:, :, :3].sum(2)
    np.testing.assert_allclose(total.sum(1), truth[:, 2], atol=2e-7)
    y = np.concatenate([total[:, :, None], mass, np.pad(pair[:, :, [0, 3, 4, 6, 7]], ((0, 0), (0, 1), (0, 0)))], 2)
    y[:, :, 5:] /= y[:, :, 5:].sum(1, keepdims=True).clip(1)
    assert (y.sum(1) <= 1.00001).all()
    np.savez(FILE, y=y, hp=hp)


if __name__ == "__main__":
    main()
