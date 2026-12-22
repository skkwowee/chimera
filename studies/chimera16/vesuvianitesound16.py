"""Vesuvianite. Anonymous close sectors for all ten replay slots.

Interpolate positions between through-clock samples. Use listener
yaw at the start of each eight-tick bin as a reference. Each bin
spans offsets minus seven through zero from its end. Reject bins
with a nearby teammate emitting the same sound. Only a sector and
channel are retained, alongside past and present facing. Exclude
historical sample gaps. These arbitrary masks and distances are
diagnostics, not measured audibility. No event after the pause
affects any cue. Inputs use privileged spectator geometry.
"""

import numpy as np
import pandas as pd
from axinitepair16 import CACHE, J, load
from history16 import OUT

BANK = CACHE / "vesuvianitesound-local.npz"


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
    before = poses[:, :, :, 3].transpose(0, 2, 1)
    current = x[np.arange(len(ix)), off.searchsorted(age)]
    np.testing.assert_array_equal(z["ten_live"], current[:, :, 5] > 0)
    bank.update(yaw=current[:, :, 3], start=before)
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
    heading = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    for name, limit in (("near", 600), ("broad", np.where(channel[:, None], 2000, 1100))):
        rr, j = np.where(valid & ~friend & (span <= limit))
        idx = (r[rr], j, channel[rr], seg[rr])
        angle = wrap(heading[rr, j] - before[r[rr], j, seg[rr]])
        code = np.floor((angle + 15) / 30).astype(int) % 12
        flags = np.zeros((*mute.shape, 12), bool)
        flags[(*idx, code)] = True
        bank[name] = flags & ~mute[..., None]
        assert not bank[name][~z["ten_live"]].any()
        print(name, bank[name].sum((0, 1, 3, 4)), flush=True)
    vec = current[:, J, :3] - current[:, :, None, :3]
    bank["bearing"] = np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))
    assert (bank["near"] <= bank["broad"]).all()
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(bank)
            for k in bank:
                np.testing.assert_array_equal(f[k], bank[k])
    else:
        np.savez(BANK, **bank)


if __name__ == "__main__":
    main()
