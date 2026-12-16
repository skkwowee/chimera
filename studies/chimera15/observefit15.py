"""Test whether synchronized replay states add information beyond movement."""

import sys

import numpy as np
import torch
from fineplayer15 import FRESH, SEEDS, objective
from scene15 import Scene, main
from swing15 import DEST
from torch import nn

MODES = ("zero", "all", "peer", "now", "spotted", "flash", "scope", "objective")


class Extended(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.embed[0] = nn.Linear(80, 64)


def transform(inputs, mode):
    c, x, alive = inputs
    if mode == "zero":
        extra = torch.zeros((*x.shape[:-1], 4), device=x.device)
    else:
        a = np.load(DEST / "observed_local.npy")
        a[..., 1] = a[..., 1].clip(0, 5) / 5
        if mode in MODES[4:]:
            a[..., np.arange(4) != MODES[4:].index(mode)] = 0
        if mode == "now":
            a[:, :-1] = 0
        if mode == "peer":
            # Move complete traces only among currently active teammates.
            raw = a.reshape(len(a), 17, 2, 5, 4)
            valid = alive.cpu().numpy().reshape(-1, 2, 5).astype(bool)
            rank = valid.cumsum(2) - 1
            order = np.argsort(~valid, axis=2, kind="stable")
            index = np.take_along_axis(order, (rank + 1) % valid.sum(2, keepdims=True).clip(min=1), 2)
            index = np.where(valid, index, np.arange(5))
            rotated = np.take_along_axis(raw, index[:, None, :, :, None], axis=3)
            np.testing.assert_allclose(rotated.sum(3), raw.sum(3), atol=1e-6)
            a = rotated.reshape(a.shape)
        extra = torch.tensor(a, device=x.device)
    return c, torch.cat([x, extra], 3), alive


if __name__ == "__main__":
    modes = tuple(sys.argv[1:]) or MODES
    assert set(modes) <= set(MODES)
    main(
        "observefit",
        modes,
        (*SEEDS, *FRESH),
        extra=objective,
        map_transform=transform,
        exclude_maps=False,
        factory=Extended,
    )
