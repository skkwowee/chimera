"""Isolate historical behavior while preserving each player's current state."""

import sys

import numpy as np
import torch
from proxy15 import main
from rotations15 import FRESH, make
from swing15 import DEST

MODES = ("pair", "freeze", "reverse", "short", "scramble", *(f"swap{k}" for k in range(1, 5)))
COLS = [3, 4, 5, 10, 11, 12]


def alter(x, live, mode, order=None):
    out = make(x, live, "combined", 0)
    if mode == "pair":
        return out
    past = out[:, :-1, :, COLS]
    if mode == "freeze":
        changed = out[:, -1:, :, COLS].expand_as(past)
    elif mode == "reverse":
        changed = past.flip(1)
    elif mode == "short":
        changed = past.clone()
        changed[:, :12] = past[:, 12:13]
    elif mode == "scramble":
        changed = past.gather(1, order[:, :, None, None].expand_as(past))
    else:
        changed = past.reshape(len(x), 16, 2, 5, -1).roll(int(mode[-1]), 3).flatten(2, 3)
    out[:, :-1, :, COLS] = torch.where(live.all(1)[:, None, None, None], changed, past)
    return out


def transform(inputs, mode):
    _, x, live = inputs
    order = torch.tensor(np.random.default_rng(1515).random((len(x), 16)).argsort(1), device=x.device)
    return torch.cat(
        [alter(a, b, mode, c) for a, b, c in zip(x.split(512), live.split(512), order.split(512), strict=True)]
    )


def check():
    x = torch.randn(4, 17, 10, 76)
    live = torch.ones(4, 10, dtype=torch.bool)
    live[2, 0] = False
    base = alter(x, live, "pair")
    for mode in MODES:
        z = transform((None, x, live), mode)
        torch.testing.assert_close(z[:, -1], base[:, -1])
        torch.testing.assert_close(z[2], x[2])
        if mode.startswith("swap"):
            for side in (slice(5), slice(5, 10)):
                torch.testing.assert_close(z[:, :-1, side].sort(2).values, base[:, :-1, side].sort(2).values)
        if mode in ("reverse", "scramble"):
            torch.testing.assert_close(z.sort(1).values, base.sort(1).values)
        if mode == "freeze":
            torch.testing.assert_close(z[0], base[0, -1:].expand_as(z[0]))
    print("Current state and historical controls checked")


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main("historyorder", FRESH, MODES, transform)
        np.testing.assert_allclose(
            np.load(DEST / "historyorder-pair.npy"), np.load(DEST / "proxyroles-pair0.npy"), rtol=0, atol=1e-6
        )
