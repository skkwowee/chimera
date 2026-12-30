"""Opening shooter readiness at tick zero with matched history swaps. Development only."""

from functools import partial

import numpy as np
from crocoitefeedraw16 import OFF, ROOT
from worldshootertarget16 import OUT, compare, evaluate, main


def features(d, k, r, src, dst, x):
    pose = np.zeros((len(d), 3, 10, 15))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            idx = {(row, t, p): j for j, (row, t, p) in enumerate(zip(z["r"], z["t"], z["p"], strict=True))}
            take = [idx[(d.trigger_row.iloc[h], d.trigger_tick.iloc[h], k[h])] for h in ix]
            pose[ix] = z["x"][take][:, np.isin(OFF, [-16, -8, 0])]
    old, mid, now = pose.transpose(1, 0, 2, 3)
    live = now[:, :, 5] > 0
    assert (live.sum(1) == 9).all()
    missing = (old[:, :, 5] <= 0) | (mid[:, :, 5] <= 0)
    print("missing", (missing & live).sum())
    np.testing.assert_allclose(now[r, src, 5] / 100, x[:, -8], atol=1e-6)
    np.testing.assert_allclose(now[r, dst, 5] / 100, x[:, -7], atol=1e-6)
    early = np.linalg.norm(mid[:, :, :2] - old[:, :, :2], axis=2).clip(0, 35) / 35
    recent = np.linalg.norm(now[:, :, :2] - mid[:, :, :2], axis=2).clip(0, 35) / 35
    brake = np.maximum(0, early - recent)
    movement = np.stack([recent, brake, now[:, :, 11], now[:, :, 11] - mid[:, :, 11]], axis=2)
    movement[missing] = 0
    movement = np.concatenate([movement, missing[:, :, None]], axis=2)
    gear = np.stack([now[:, :, 8].clip(0, 30) / 30, now[:, :, 8] <= 0, now[:, :, 9], now[:, :, 10]], axis=2)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    history = np.zeros((len(d), 10, 6))
    for h, (row, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [row, row + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        lag = t - tick
        for j, (low, high) in enumerate(((0, 4), (5, 12), (13, 31))):
            valid = (lag >= low) & (lag <= high) & (gun == 1)
            fire = valid & (kind == 2) & (a >= 0) & (a < 10)
            hurt = valid & (kind == 0) & (hp > 0) & (b >= 0) & (b < 10)
            history[h, :, j] = np.bincount(a[fire], minlength=10).clip(0, 4)
            history[h, :, j + 3] = np.bincount(b[hurt], weights=hp[hurt], minlength=10).clip(0, 100) / 100
    peer = np.tile(np.arange(10), (len(d), 1))
    for same in (True, False):
        team = live & ((np.arange(10) // 5 == k[:, None] // 5) == same)
        slots = np.where(team)[1].reshape(len(d), -1)
        peer[np.arange(len(d))[:, None], slots] = np.roll(slots, 1, axis=1)
    other = peer[r, src]
    assert (other != src).all() and live[r, other].all() and (other // 5 == src // 5).all()
    all_features = np.concatenate([movement, gear, history], axis=2)
    return dict(
        motion=movement[r, src],
        gear=gear[r, src],
        fire=history[r, src, :3],
        incoming=history[r, src, 3:],
        full=all_features[r, src],
        peer=all_features[r, other],
    )


if __name__ == "__main__":
    main(extension=partial(compare, extension=partial(evaluate, features=features), all_pairs=True))
