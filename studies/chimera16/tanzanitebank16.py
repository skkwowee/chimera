"""Tanzanite. Cache both sides of Spodumene's quiet five-on-five flashes.

Only development episodes, only poses through tick +32. Reorder to
receiving then throwing side, preserving stable slots within sides.
Use static world and smoke checks for current and projected poses.
Keep targets separate. Include footsteps reported through the read.
For each team mark a unique first shooter up to +128, contact by that
shooter, doing so before any opposing gun damage, surviving to +320
or round end, and later trade if killed by enemy gunfire. A trade is
an ally killing that killer with gunfire within 128 more ticks and by
+320, surviving that return tick. Ties are not trades.
"""

import numpy as np
from spodumenecue16 import OUT, data, deaths, features
from willowfinvalue16 import CACHE

BANK = OUT / "tanzanitebank-strict-sample-local.npz"
SPLIT = ("strict", "teams", "maps", "clean")


def events(z):
    n = len(z["r"])
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    a, b = np.searchsorted(log[:, 0], [z["r"], z["r"] + 1])
    noise = np.zeros((n, 10, 3), np.float32)
    killer = np.full((n, 10), 10, int)
    shot = np.full((n, 10), 129, int)
    for h, (start, end) in enumerate(zip(a, b, strict=True)):
        _, tick, i, j, gun, kind, _ = log[start:end].T
        dt = tick - z["tick"][h]
        foot = (kind == 3) & (i >= 0) & (dt >= -64) & (dt <= 32)
        np.add.at(noise[h], (i[foot], (dt[foot] >= 0).astype(int) + (dt[foot] > 16)), 1)
        dead = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 1) & (gun == 1) & (dt > 32) & (dt <= 320)
        killer[h, j[dead]] = i[dead]
        fire = (i >= 0) & (gun == 1) & (kind == 2) & (dt > 32) & (dt <= 128)
        np.minimum.at(shot[h], i[fire], dt[fire])
    np.testing.assert_array_equal(noise[:, :, 0], z["prior"][:, :, 1])
    return noise, killer, shot


def build(z):
    order = np.stack([z["i"], z["j"]], 1)
    n = len(order)
    r = np.arange(n)[:, None, None]
    m = features(z)
    a = {k: np.stack(z["geo"][k], -1).astype("f") for k in ("current", "advance", "reverse", "frozen")}
    a.update(linear=m["advance"], r=z["r"], tick=z["tick"], order=order, win=z["win"])
    noise, killer, shot = events(z)
    x = z["x"][:, [2, 4, 5, 6]]
    a.update(
        step=noise[r, order],
        pos=x.transpose(0, 2, 1, 3)[r, order],
        who=z["who"],
        seconds=z["frame"].seconds.to_numpy(),
        fresh=((z["x"][:, 3, :, 14] == 0) & (z["x"][:, 4, :, 14] > 0))[r, order],
    )
    dt = deaths(z["r"], z["tick"])
    k = killer.clip(max=9)
    v = killer[np.arange(n)[:, None], k]
    lag = dt[np.arange(n)[:, None], k] - dt
    trade = (
        (killer < 10)
        & (v < 10)
        & (lag > 0)
        & (lag <= 128)
        & (dt[np.arange(n)[:, None], v.clip(max=9)] > dt[np.arange(n)[:, None], k])
    )
    fire = shot[r, order]
    down = dt[r, order]
    given = z["when"].min(2)[r, order]
    assert (given >= fire).all()
    first = (fire == fire.min(2, keepdims=True)) & (fire <= 128)
    first &= first.sum(2, keepdims=True) == 1
    hit = first & (given <= 128)
    ahead = hit & (given < given[:, ::-1].min(2, keepdims=True))
    clean = ahead & (down > 320)
    returned = first & trade[r, order]
    label = np.stack([first, hit, ahead, clean, first & (fire >= 96), first & (down <= 320), returned], -1)
    np.testing.assert_array_equal(label[:, 0][:, :, [0, 4, 1, 3]], z["y"])
    assert not (clean & returned).any()
    a.update(label=label, fire=fire, dealt=given, down=down, killer=killer[r, order])
    with np.load(CACHE) as f:
        codes = f["codes"][z["r"]]
        common = f["overlap"]
    for s in SPLIT:
        out = []
        for tr, te in z["plans"]["strict" if s == "clean" else s]:
            u, b = tr[z["group"]], te[z["group"]]
            if s == "clean":
                u = u & (common[np.unique(codes[b])].max(0)[codes] == 0)
            assert u.any() and b.any() and not (u & b).any()
            out.append([u, b])
        a[s] = np.stack(out, 1)
        assert (a[s][1].sum(0) == 1).all()
    return a


if __name__ == "__main__":
    a = build(data())
    print("Both team totals", a["label"].sum((0, 2)), flush=True)
    for k in SPLIT:
        print(k, a[k].shape, a[k][0].sum(1).min(), flush=True)
    np.savez(BANK, **a)
