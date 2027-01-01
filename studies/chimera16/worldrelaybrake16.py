"""Pre-contact lateral speed changes and first firearm damage. Development only."""

from functools import partial

import numpy as np
from worldrelayahead16 import evaluate, run, score
from worldrelayland16 import read, rotate


def brake(frame, base, now, prev, dt, v, k, reverse, aim, label, when, s, sample):
    z = read()
    src = frame.source_row.to_numpy()
    ix = frame.contact_index.to_numpy()
    assert (ix >= 2).all()
    np.testing.assert_array_equal(z["x"][src, ix], now)
    old = z["x"][src, ix - 2]
    gap = (z["off"][ix - 1] - z["off"][ix - 2]) / 64
    t = np.arange(len(frame))
    axis = now[t, k, :2] - now[t, v, :2]
    axis = axis[:, [1, 0]] * [-1, 1]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True).clip(min=1)

    def lateral(x, y, duration):
        return ((x[:, :, :2] - y[:, :, :2]) * axis[:, None]).sum(2) / duration[:, None] / 250

    a = lateral(prev, old, gap)
    b = lateral(now, prev, dt)
    live = (old[:, :, 5] > 0) & (prev[:, :, 5] > 0) & (now[:, :, 5] > 0)
    peer = rotate(live)

    def features(actor):
        assert live[t, actor].all()
        initial = a[t, actor]
        final = b[t, actor]
        mag = np.abs(final)

        def change(first, last):
            return np.c_[
                np.maximum(np.abs(first) - np.abs(last), 0),
                np.maximum(-first * last, 0),
                (np.abs(first) > 0.4) & (np.abs(last) < 0.2),
            ]

        other = peer[t, actor]
        controls = np.c_[mag, final, mag < 0.2, now[t, actor, 8] > 0, now[t, actor, 9:12]]
        return controls, change(initial, final), change(a[t, other], b[t, other]), np.abs(initial)

    hv, h, hs, hi = features(v)
    kv, g, gs, gi = features(k)
    print(
        "braking transitions", h[:, 2].sum(), g[:, 2].sum(), "interval ticks", np.unique(gap * 64), np.unique(dt * 64)
    )
    tight = aim[:, :2] ** (16 / 5)
    state = np.c_[base, aim, tight, hv, kv, dt, gap]
    x = np.c_[state, h, g, hs, gs, hi, gi]
    names = ["current", "tight", "speed", "helper", "killer", "brake", "swap", "history", "combined"]
    masks = np.zeros((len(names), x.shape[1]))
    masks[:, : base.shape[1] + 3] = 1
    masks[1:, : base.shape[1] + 5] = 1
    masks[2:, : state.shape[1]] = 1
    masks[3, -14:-11] = 1
    masks[4, -11:-8] = 1
    masks[5, -14:-8] = 1
    masks[6, -8:-2] = 1
    masks[7:, -2:] = 1
    masks[8, -14:-8] = 1
    score(frame, x, names, masks, label, when, s, sample, "worldrelaybrake16", "brake")


if __name__ == "__main__":
    run(partial(evaluate, project=brake))
