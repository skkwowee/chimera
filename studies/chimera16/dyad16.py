"""Recall responses to the same damaged player in strictly earlier regulation rounds."""

import sys

import numpy as np
import pandas as pd
import torch
from habit16 import Network as Habit
from response16 import response
from social16 import main
from timing16 import pack as timing

PROFILE = "dyad"
MODES = ("person", "peer", "side", "mass", "current", "winner")


def recall(d, h):
    src = np.full((len(h), 10, 10, 2), -1, np.int8)
    x = response(h, sources=src)
    i, u, t, k = np.nonzero(src >= 0)
    j = src[i, u, t, k]
    assert (u != j).all() and ((u // 5 != j // 5) == k).all()
    rounds = d["round"].to_numpy()
    group = d.groupby(["series", "demo", (rounds - 1) // 12]).ngroup().to_numpy()
    slot = (rounds - 1) % 12
    stats = np.zeros((group.max() + 1, 12, 10, 10, 4), np.float32)
    a = x[i, u, t, 7 * k + 4]
    b = x[i, u, t, 7 * k + 5]
    c = x[i, u, t, 7 * k + 6]
    np.add.at(stats, (group[i], slot[i], u, j), np.stack([a, b, c, np.ones_like(a)], 1))
    prior = np.zeros_like(stats)
    prior[:, 1:] = stats[:, :-1].cumsum(1)
    prior[group[rounds > 24]] = 0
    pair = prior[group[i], slot[i], u, j]
    total = prior.reshape(len(stats), 12, 10, 2, 5, 4).sum(4)[group[i], slot[i], u, j // 5]
    # Keep the same amount of pair support when replacing its mean by the side mean.
    mass = pair[:, 3:] / (pair[:, 3:] + 10)
    v = np.zeros((*src.shape, 7), np.float32)
    v[i, u, t, k] = np.concatenate(
        [pair[:, :3] / (pair[:, 3:] + 10), mass * total[:, :3] / np.maximum(total[:, 3:], 1), mass], 1
    )
    assert not v[(slot == 0) | (rounds > 24)].any()
    return x, v


def pack_rounds(d, h, r):
    x, v = recall(d, h)
    return np.concatenate([timing(h, r)[:, :, :140], x.reshape(len(h), 10, 150), v.reshape(len(h), 10, 140)], 2)


class Network(Habit):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.encoder = torch.nn.GRU(37, 24, batch_first=True)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, x, v = a[idx[:, -1]].split([140, 150, 140], 2)
        v = v.reshape(n, 10, 10, 2, 7)
        ref = v[..., 3:6] if self.mode == "side" else v[..., :3]
        past = torch.cat([ref, v[..., 6:]], 4)
        if self.mode == "peer":
            past = past.gather(1, peer[:, :, None, None, None].expand_as(past))
        if self.mode == "mass":
            past = torch.cat([ref * 0, v[..., 6:]], 4)
        if self.mode == "current":
            past = past * 0
        features = torch.cat([cur.reshape(n, 10, 10, 14), x.reshape(n, 10, 10, 15), past.flatten(3)], 3)
        return self.encode(c, z, features)


def check():
    d = pd.DataFrame(dict(series=[1] * 6, demo=[1] * 6, round=[2, 1, 2, 13, 25, 26]))
    h = np.zeros((6, 17, 10, 14))
    h[:, :, :, 5] = 100
    h[:, 6:, 1, 5] = 40
    h[:, :, 1, 0] = 100
    h[:, 7:, 0, 0] = 50
    _, v = recall(d, h)
    np.testing.assert_allclose(v[0, 0, 0, 0, 6], 6 / 16)
    np.testing.assert_allclose(v[0, 0, 0, 0, 1], 0.5 / 16)
    assert not v[[1, 3, 4, 5]].any()
    h[2] = 0
    np.testing.assert_array_equal(v[0], recall(d, h)[1][0])
    h[1, 6:, 1, 5] = 100
    h[1, 6:, 2, 5] = 40
    assert not recall(d, h)[1][0, 0, 0, 0].any()
    print("Verified source matching, strict chronology, half resets and overtime exclusion")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
