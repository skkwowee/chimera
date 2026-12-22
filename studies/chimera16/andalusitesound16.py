"""Andalusite. Recent gun and step timestamps without source identities.

Through the current tick keep the last 32 ticks of nearby opposing
reports and personal fire. Interpolate only between known poses. Exclude
any eight-tick block with a nearby teammate making the same sound. An
anonymous timestamp is not evidence that the player heard something.
Preserve demo time for testing, alongside broad and unmasked controls.
"""

import numpy as np
import pandas as pd
from axinitepair16 import CACHE, load
from history16 import OUT

BANK = CACHE / "andalusitesound-local.npz"


def wrap(a):
    return (a + 180) % 360 - 180


def main():
    z = load()
    keys = ("r", "tick", "v", "age")
    bank = {k: z[k] for k in keys}
    with np.load(OUT / "refugegrid-local.npz") as b:
        ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
        )
        assert ix.min() >= 0
        off = b["off"]
        x = b["x"][ix]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    e = ev[(ev[:, 2] >= 0) & ((ev[:, 5] == 3) | ((ev[:, 5] == 2) & (ev[:, 4] == 1)))]
    lo, hi = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    size = hi - lo
    r = np.repeat(np.arange(len(ix)), size)
    at = np.arange(len(r)) + (lo + size - size.cumsum())[r]
    elapsed = z["tick"][r] + z["age"][r] - e[at, 1]
    keep = (elapsed >= 0) & (elapsed < 32)
    r, h, at = r[keep], elapsed[keep], at[keep]
    who = e[at, 2]
    channel = (e[at, 5] == 2).astype(int)
    age = z["age"]
    seg = h // 8
    right = off.searchsorted(age[r] - h)
    left = right - 1
    assert (off[right] <= age[r]).all() and (left >= 0).all()
    alpha = (age[r] - h - off[left]) / (off[right] - off[left])
    past = age[:, None] - np.array([8, 16, 24, 32])
    source = off.searchsorted(past, side="right") - 1
    poses = x[np.arange(len(age))[:, None], source]

    current = x[np.arange(len(ix)), off.searchsorted(age)]
    np.testing.assert_array_equal(z["ten_live"], current[:, :, 5] > 0)

    p = x[r, left, :, :3] * (1 - alpha[:, None, None]) + x[r, right, :, :3] * alpha[:, None, None]
    delta = p[np.arange(len(r)), who, None, :] - p
    span = np.linalg.norm(delta, axis=2)
    slot = np.arange(10)[None, :]
    path = (x[r, left, :, 5] > 0) & (x[r, right, :, 5] > 0) & (poses[r, seg, :, 5] > 0)
    valid = path & path[np.arange(len(path)), who, None] & z["ten_live"][r]
    friend = who[:, None] // 5 == slot // 5
    mask = valid & friend & (slot != who[:, None]) & (span <= np.where(channel[:, None], 2000, 1100))
    mute = np.zeros((len(ix), 10, 2, 4), bool)
    rr, j = np.where(mask)
    mute[r[rr], j, channel[rr], seg[rr]] = True
    own = np.zeros((len(ix), 10, 32), bool)
    gun = channel == 1
    own[r[gun], who[gun], h[gun]] = True
    own &= z["ten_live"][:, :, None]
    bank["own"] = np.packbits(own, axis=2)
    for name, limit in (("near", 600), ("broad", np.where(channel[:, None], 2000, 1100))):
        rr, j = np.where(valid & ~friend & (span <= limit))
        idx = (r[rr], j, channel[rr], h[rr])
        flags = np.zeros((len(ix), 10, 2, 32), bool)
        flags[idx] = True
        if name == "near":
            bank["open"] = np.packbits(flags, axis=3)
        flags &= ~mute.repeat(8, axis=3)
        bank[name] = np.packbits(flags, axis=3)
        assert not flags[~z["ten_live"]].any()
        with np.load(CACHE / "vesuvianitesound-local.npz") as f:
            np.testing.assert_array_equal(flags.reshape(len(ix), 10, 2, 4, 8).any(4), f[name].any(4))
        print(name, flags.sum((0, 1, 3)))
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(bank)
            for k in bank:
                np.testing.assert_array_equal(f[k], bank[k])
    else:
        np.savez(BANK, **bank)


if __name__ == "__main__":
    main()
