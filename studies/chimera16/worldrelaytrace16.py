"""Pre-kill movement, turning and emission history with matched live swaps."""

from itertools import permutations

import numpy as np
from crocoitefeedraw16 import OFF, ROOT
from worldrelayactor16 import OUT, run


def history(d, x, slots, current):
    n = len(d)
    t = np.arange(n)[:, None]
    me = x[t, slots, :5]
    past = np.empty((n, 4, 3, 5))
    valid = np.zeros((n, 4), bool)
    for (series, demo), g in d.groupby(["series", "demo"]):
        ix = g.index.to_numpy()
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            rows = g.row.to_numpy()
            np.testing.assert_array_equal(z["t"][rows], g.tick)
            chosen = z["x"][rows][:, np.isin(OFF, [-16, -8, -1])]
            pose = chosen[np.arange(len(ix))[:, None], :, slots[ix]]
            valid[ix] = (pose[:, :, :, 5] > 0).all(2)
            past[ix] = pose[:, :, :, :5]
    cues = np.zeros((n, 4, 2))
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    for h, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, _, gun, kind, _ = log[lo:hi].T
        dt = tick - row.tick
        for j, flag in enumerate([(kind == 2) & (gun == 1), kind == 3]):
            selected = flag & (dt < 0) & (dt >= -32)
            cues[h, :, j] = np.where(slots[h, :, None] == a[selected], np.exp(dt[selected] / 16), 0).max(1, initial=0)
    # Match the whole quartet without using history or outcomes.
    options = np.array([p for p in permutations(range(4)) if all(j != v for j, v in enumerate(p))])
    geo = current[:, :, :6]
    cost = ((geo[:, :, None, :] - geo[:, None, :, :]) ** 2).sum(3)
    peer = options[cost[:, np.arange(4), options].sum(2).argmin(1)]
    assert (peer != np.arange(4)).all()
    delta = np.diff(past, axis=2)
    print("missing histories", (~valid).sum())
    delta[~valid] = 0
    delta[:, :, :, 3:] = (delta[:, :, :, 3:] + 180) % 360 - 180
    k = x[t, d.k.to_numpy()[:, None], :3]
    heading = k - me[:, :, :3]
    unit = heading / np.linalg.norm(heading, axis=2, keepdims=True).clip(min=1)

    def encode(src):
        velocity = delta[t, src, :, :3] * (64 / np.array([8, 7]))[None, None, :, None] / 250
        speed = np.linalg.norm(velocity, axis=3)
        approach = (velocity * unit[:, :, None, :]).sum(3)
        turn = delta[t, src, :, 3:] / 45
        return np.concatenate(
            [speed, approach, speed[:, :, :1] - speed[:, :, 1:], turn.reshape(n, 4, 4), cues[t, src]], axis=2
        ).clip(-2, 2)

    real = encode(np.broadcast_to(np.arange(4), peer.shape))
    wrong = encode(peer)
    print("changed survivor histories", np.any(np.abs(real - wrong) > 1e-6, axis=2).sum(), "of", n * 4)
    feat = np.concatenate([current, real, wrong], axis=2)
    np.testing.assert_array_equal(feat[:, :, :14], current)
    assert np.isfinite(feat).all()
    names = ["state", "motion", "turn", "emissions", "history", "swapped"]
    mask = np.repeat(
        [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 1, 0], [1, 1, 1, 1, 0], [1, 0, 0, 0, 1]],
        [14, 5, 4, 2, 11],
        axis=1,
    )
    return feat, mask, names


if __name__ == "__main__":
    run(history)
