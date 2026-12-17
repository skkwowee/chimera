"""Learn directed attention over the previous half-second of other players' actions."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from timing16 import pack as timing
from torch import nn

PROFILE = "attend"
MODES = ("person", "peer", "uniform", "distance", "current", "winner")


def pack(h, r):
    x = timing(h, r)[:, :, :140].reshape(len(h), 10, 10, 14)
    geometry = h[:, -11:-1, :, :3].transpose(0, 2, 1, 3) / 600
    active = (h[:, -11:-1, :, 5] > 0).transpose(0, 2, 1)
    return np.concatenate([x, geometry, active[..., None]], 3).reshape(len(h), 10, 180).astype(np.float32)


class Network(Habit):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.query = nn.Linear(14, 8)
        self.key = nn.Linear(14, 8)
        self.value = nn.Linear(14, 7)
        self.scale = nn.Parameter(torch.zeros(2))
        ids = torch.arange(10)
        same = ids[:, None] // 5 == ids[None, :] // 5
        self.register_buffer("edges", torch.stack([same & (ids[:, None] != ids[None, :]), ~same]))

    def messages(self, v):
        # At t, score sources using only the action ending just before t.
        a = v.transpose(1, 2)[:, :-1]
        x = a[..., :14]
        pos = a[..., 14:17]
        dist = torch.linalg.vector_norm(pos.unsqueeze(3) - pos.unsqueeze(2), dim=-1)
        score = self.query(x) @ self.key(x).transpose(-1, -2) / 8**0.5
        if self.mode in ("uniform", "distance"):
            score = score * 0
        strength = torch.nn.functional.softplus(self.scale)
        if self.mode == "uniform":
            strength = strength * 0
        logits = score[:, :, None] - strength[None, None, :, None, None] * dist[:, :, None]
        mask = self.edges[None, None] & (a[:, :, None, None, :, 17] > 0)
        weight = logits.masked_fill(~mask, -1e9).softmax(-1) * mask
        y = weight @ self.value(x)[:, :, None]
        y = y.transpose(2, 3).flatten(3)
        return torch.cat([torch.zeros_like(y[:, :1]), y], 1).transpose(1, 2)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        v = a[idx[:, -1]].reshape(n, 10, 10, 18)
        msg = self.messages(v)
        if self.mode == "peer":
            msg = msg.gather(1, peer[:, :, None, None].expand_as(msg))
        if self.mode == "current":
            msg = msg * 0
        return self.encode(c, z, torch.cat([v[..., :14], msg, v[..., 17:]], 3))


def check():
    torch.manual_seed(16)
    model = Network(10, 180, "person")
    v = torch.randn(2, 10, 10, 18)
    v[..., 17] = 1
    m = model.messages(v)
    assert not m[:, :, 0].any()
    v[:, :, 5:] = 0
    torch.testing.assert_close(m[:, :, :6], model.messages(v)[:, :, :6])
    assert not model.messages(v)[:, :, 6:].any()
    v[..., 17] = 0
    v[:, 0, :, 17] = 1
    y = model.messages(v)
    assert not y[:, 0].any() and not y[:, 1:5, :, 7:].any() and not y[:, 5:, :, :7].any()
    torch.testing.assert_close(y[:, 1, 1:, :7], model.value(v[:, 0, :-1, :14]))
    print("Verified prefix, side masks, empty neighborhoods, singleton and self exclusion")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
