"""Aragonite. Refresh all ten inventories after a fresh wound.

Every still-active, preplant development round is eligible. Use
one clock per distinct round and tick at each offset. Don't require
either participant or a teammate to have survived. Use only sampled
inventory at each reading. Verify all 10 health values against
Refuge's independent extraction. No player account IDs retained.
"""

import time

import numpy as np
from refugegrid16 import OUT, development, read
from ripplekit16 import sample, sources

AGES = (0, 64, 128)
FILE = OUT / "aragoniteitem-inventory-local.npz"


def clocks(b):
    ix, ages = [], []
    for h in AGES:
        valid = (b["tick"] + h < b["plant"]) & (b["remaining"] > h)
        ids = np.flatnonzero(valid)
        k = np.unique(b["r"][ids] * 10**7 + b["tick"][ids], return_index=True)[1]
        ids = ids[k]
        i = np.searchsorted(b["off"], h)
        active = (b["x"][ids, i, :, 5] > 0).reshape(-1, 2, 5).any(2).all(1)
        ids = ids[active]
        ix.append(ids)
        ages.append(np.full(len(ids), h))
    return np.concatenate(ix), np.concatenate(ages)


def main():
    b = read()
    ix, h = clocks(b)
    tick = b["tick"][ix] + h
    z = dict(tick=tick, now=b["x"][ix, np.searchsorted(b["off"], h)], start=b["start"][ix])
    frame = development()[0].iloc[b["r"][ix]]
    key = frame.series.astype(str) + "/" + frame.demo
    groups = frame.groupby(key.to_numpy()).indices
    paths = {k: p for p, k in sources() if k in groups}
    assert len(paths) == len(groups) == 83
    kit = np.zeros((len(ix), 10, 13), "i2")
    start = time.monotonic()
    print("clocks", np.unique(h, return_counts=True), flush=True)
    for j, (name, idx) in enumerate(groups.items(), 1):
        kit[idx] = sample(paths[name], z, idx)
        if j % 10 == 1:
            print(j, name, round(time.monotonic() - start, 1), flush=True)
    held = kit[:, :, 0] > 0
    assert (held.sum(1) <= 1).all() and not held[:, 5:].any()
    print("carried, selected", held.sum(), (kit[:, :, 12] == 3).sum(), flush=True)
    np.savez_compressed(FILE, ix=ix, r=b["r"][ix], age=h, tick=tick, kit=kit)


if __name__ == "__main__":
    main()
