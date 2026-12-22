"""Garnet. Anonymous gun and step reports at wound clocks.

Latest sampled positions at or before each report. Freeze the
bearing reference at the last sample before each eight-tick bin.
Mask same-channel teammate emissions in range in the same bin.
Assume friendly information sharing. Smoke, walls, scope and
flash inform potential visibility. No measured perception.
Only anonymous estimated screen flags and sectors are retained.
"""

import numpy as np
import pandas as pd
from garnetbank16 import OUT
from garnetbank16 import load as source
from history16 import development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

BANK = OUT / "garnetsense-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "age", "v"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def notes(z, bank, idx, raw):
    sound = raw[(raw[:, 2] >= 0) & ((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1)))]
    lo, hi = np.searchsorted(sound[:, 0], [z["r"], z["r"] + 1])
    clock = z["tick"] + z["age"]
    off = bank["off"]
    ear = np.arange(10)
    result = np.zeros((len(clock), 10, 2, 4, 4), bool)
    for h, (l, r) in enumerate(zip(lo, hi, strict=True)):
        times = sound[l:r, 1]
        keep = (times <= clock[h]) & (times > clock[h] - 32)
        if not keep.any():
            continue
        rows = sound[l:r][keep]
        lag = clock[h] - rows[:, 1]
        bin_id = lag // 8
        channel = (rows[:, 5] == 2).astype(int)
        sender = rows[:, 2]
        offset = z["age"][h]
        now = np.searchsorted(off, offset - lag, side="right") - 1
        before = np.searchsorted(off, offset - 8 * (bin_id + 1), side="right") - 1
        x = bank["x"][idx[h]]
        pos = x[now, :, :3]
        vec = pos[np.arange(len(pos)), sender, None] - pos
        close = np.linalg.norm(vec, axis=-1) <= np.where(channel, 2000, 1100)[:, None]
        close &= (ear != sender[:, None]) & (x[now, :, 5] > 0)
        friendly = ear // 5 == sender[:, None] // 5
        code = 10 * (4 * channel[:, None] + bin_id[:, None]) + ear
        masked = np.bincount(code[close & friendly], minlength=80) > 0
        t, j = np.where(close & ~masked[code])
        delta = np.degrees(np.arctan2(vec[t, j, 1], vec[t, j, 0])) - x[before[t], j, 3]
        quadrant = (((delta + 45) % 360) // 90).astype(int) % 4
        result[h, j, channel[t], bin_id[t], quadrant] = True
    return result


def main():
    z = source()
    d = development()[0]
    b = read()
    keys = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]])
    assert keys.is_unique
    idx = keys.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]]))
    assert idx.min() >= 0
    at = np.searchsorted(b["off"], z["age"])
    x = b["x"][idx, at]
    np.testing.assert_array_equal(z["injured_hp"], x[np.arange(len(x)), z["v"], 5])
    tick = z["tick"] + z["age"]
    wall, smoke = rays(d.iloc[z["r"]].reset_index(drop=True), x, (tick - b["start"][idx]) / 64)
    enemy = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    view = wall & enemy & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0)
    sight = (view & ~smoke).any(2)
    print("sight", sight.sum(), "smoke exclusions", (view.any(2) & ~sight).sum(), flush=True)
    with np.load(OUT / "popfire-local.npz") as f:
        signals = notes(z, b, idx, f["events"])

    def friend(a):
        i = np.arange(len(idx))
        return a[i[:, None], 5 * z["side"][:, None] + np.arange(5)]

    result = {k: z[k] for k in ("r", "tick", "age", "v")}
    result.update(notes=friend(signals), screen=friend(sight))
    print("reports", result["notes"].any((3, 4)).sum((0, 1)), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
