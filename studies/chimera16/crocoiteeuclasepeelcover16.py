"""Directed support from teammates able to cover a particular opponent.
Only original-clock kit and projected sight enter the features."""

import numpy as np
from crocoiteeuclasefirecontext16 import experiment
from crocoiteeuclaseonsetgun16 import KIT, ROOT, design, rotate, state

FILE = ROOT / "crocoiteeuclasepeelcover-local.npz"
MODES = ("none", "ready", "wrong", "past", "aim", "both", "now", "later", "onlyown", "onlyenemy")


def network(a, b):
    t, u, v = a["t"], a["u"], a["v"]
    ix, slot = np.where(a["live"])
    r, i, k = t[ix], u[ix], v[ix, slot]
    n = len(b["q"])
    x = a["x"]
    sight = np.zeros((n, 10, 10, 4), "f")
    focus = np.zeros_like(sight)
    sight[r, i, k] = x[ix, slot][:, [18, 24, 30, 36]]
    focus[r, i, k] = x[ix, slot][:, [21, 27, 33, 39]]
    assert np.all(focus <= sight)
    return sight, focus, (r, i, k, ix, slot)


def availability(b, mode):
    _, _, loaded, wait, *_ = state(b, 0 if mode == "past" else 1)
    if mode == "wrong":
        idx = rotate(b["x"][:, 1, :, 10] > 0)
        loaded = np.take_along_axis(loaded, idx, axis=1)
        wait = np.take_along_axis(wait, idx, axis=1)
    horizon = np.array([0, 16, 32, 48])
    if mode == "now":
        horizon *= 0
    if mode == "later":
        horizon += 8
    return loaded[:, :, None] * np.exp(-np.maximum(0, wait[:, :, None] - horizon) / 10)


def features(a, b, mode):
    x = design(a, b, "combined")
    sight, focus, (r, i, k, ix, slot) = network(a, b)
    ready = availability(b, mode)
    views = sight.copy() if mode not in ("aim", "both") else 0.25 * sight + 0.75 * focus
    if mode not in ("none", "aim"):
        views = views * ready[:, :, None, :]
    if mode == "none":
        views *= 0
    crowd = views.sum(1)
    for off, source, target in ((0, i, k), (41, k, i)):
        if (mode == "onlyown" and off) or (mode == "onlyenemy" and not off):
            continue
        help_count = crowd[r, target] - views[r, source, target]
        raw = sight.sum(1)[r, target] - sight[r, source, target]
        cols = off + np.array([22, 28, 34, 40])
        np.testing.assert_array_equal(3 * raw, x[ix, slot][:, cols])
        x[ix[:, None], slot[:, None], cols] = 3 * help_count
    return x


if __name__ == "__main__":
    experiment(KIT, MODES, features, FILE)
