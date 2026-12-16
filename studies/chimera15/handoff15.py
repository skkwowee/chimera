"""Compare prior locations inherited by teammates with contemporaneous spacing."""

import numpy as np
from contactvalue15 import compare
from densemarks15 import views
from stackmark15 import inputs
from swing15 import DEST


def features(h):
    live = h[:, -1, :, 5] > 0
    now = h[:, -1, :, :3]
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    teammate = valid & same
    rival = valid & ~same

    def dist(a, b):
        return np.linalg.norm(a[:, :, None] - b[:, None], axis=-1)

    def near(d, mask):
        return np.exp(-np.where(mask, d, np.inf).min(2) / 400)

    def total(v):
        return v.reshape(-1, 2, 5).sum(2)

    common, actual, control = [], [], []
    for start in (0, 8, 12):
        old = h[:, start, :, :3]
        moved = 1 - np.exp(-np.linalg.norm(old - now, axis=-1) / 400)
        prior, current = dist(old, old), dist(now, now)
        buddy, enemy = near(prior, teammate), near(prior, rival)
        for a in (moved, buddy, enemy, near(current, teammate), near(current, rival)):
            common.append(total(live * a))
        # Reverse the time arrow while keeping the same survivors, positions and travel distances.
        cross = dist(old, now)
        for dest, d, origin in ((actual, cross, prior), (control, cross.transpose(0, 2, 1), current)):
            partner, other = near(d, teammate), near(d, rival)
            alone = 1 - near(origin, teammate)
            for a in (partner, other, partner - other, partner * alone, other * alone, partner * other):
                dest.append(total(live * moved * a))
    return tuple(np.column_stack(z) for z in (common, actual, control))


def main():
    d, h, y, dev, _, x = inputs()
    order = [2, 0, 3, 1, 4, 6, 8, 7, 5, 9]
    for a, b in zip(features(h[:128]), features(h[:128, :, order])):
        np.testing.assert_allclose(a, b, atol=1e-5)
    frozen = np.repeat(h[:128, -1:], 17, axis=1)
    for v in features(frozen)[1:]:
        assert not v.any()
    common, actual, reverse = features(h)
    cue = views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    stable = ((h[:n, 0, :, 5] > 0) == live).all(1)
    compare(d, dev, y, np.c_[x, cue, common], actual, reverse, stable, live.all(1), "handoff", "ten", "reverse")


if __name__ == "__main__":
    main()
