"""Separate recency from alignment via shared versus independent circular shifts."""

import sys

import numpy as np
import torch
from history16 import DEST
from social16 import Social, main
from torch import nn

PROFILE = "timing"
MODES = ("person", "peer", "shared", "independent", "state", "winner")


def pack(h, r):
    f = h[:, -11:]
    live = f[:, :-1, :, 5] > 0
    speed = np.linalg.norm(np.diff(f[:, :, :, :3], axis=1), axis=-1) / 100
    turn = abs((np.diff(f[:, :, :, 3], axis=1) + 180) % 360 - 180) / 90
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -10:, :, :4]
    v = np.concatenate(
        [
            speed[..., None],
            turn[..., None],
            np.diff(f[:, :, :, 5:6], axis=1) / 100,
            np.diff(r[:, -11:], axis=1),
            f[:, 1:, :, 10:13],
            obs.clip(0, 1),
        ],
        -1,
    )
    v = np.clip(v, -4, 4) * live[..., None]
    rng = np.random.default_rng(1616)
    independent = rng.integers(10, size=(len(h), 10, 1))
    common = np.broadcast_to(rng.integers(10, size=(len(h), 1, 1)), independent.shape)
    a = np.concatenate([v.transpose(0, 2, 1, 3).reshape(len(h), 10, -1), common, independent], 2).astype(np.float32)
    assert a.shape == (len(h), 10, 142) and np.isfinite(a).all()
    return a


class Network(Social):
    def __init__(self, n, width, mode):
        super().__init__(n, 14, mode)
        self.history = nn.GRU(42, 24, batch_first=True)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        data = a[idx[:, -1]]
        x = data[:, :, :140].reshape(n, 10, 10, 14)
        if self.mode == "peer":
            x = x.gather(1, peer[:, :, None, None].expand_as(x))
        if self.mode in ("shared", "independent"):
            k = -2 if self.mode == "shared" else -1
            t = (torch.arange(10, device=x.device) + data[:, :, k, None].long()) % 10
            shifted = x.gather(2, t[:, :, :, None].expand_as(x))
            if not self.training and x.device.type == "cpu":
                torch.testing.assert_close(shifted.sum(2), x.sum(2))
            x = shifted
        if self.mode == "state":
            x = x * 0
        groups = x.reshape(n, 2, 5, 10, 14)
        pooled = groups.mean(2, keepdim=True)
        partners = (5 * pooled - groups) / 4
        signals = torch.cat([groups, partners, pooled.flip(1).expand_as(groups)], -1)
        mem = self.history(signals.reshape(n * 10, 10, 42))[1][0].reshape(n, 10, 24)
        v = self.person(torch.cat([z, mem], 2)).reshape(n, 2, 5, 24)
        pool = v.mean(2, keepdim=True)
        u = v + self.interact(torch.cat([v, pool.expand_as(v), pool.flip(1).expand_as(v)], 3))
        s = self.out(torch.cat([self.context(c), u.mean(2).flatten(1), u.amax(2).flatten(1)], 1)).flatten()
        return s, self.aux(u.flatten(1, 2))


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
