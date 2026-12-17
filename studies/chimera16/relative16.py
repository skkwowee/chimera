"""Test each player's relative resources and spacing under an scene-dependent role model."""

import sys

import torch
from additive16 import Network as Additive
from social16 import main
from timing16 import pack as pack
from torch import nn

PROFILE = "relative"
MODES = ("person", "peer", "raw", "state", "ranks", "winner")


def rank(z):
    x = z.reshape(len(z), 2, 5, 9)
    live = x[:, :, :, 8:9]
    gap = x[:, :, :, None, :8] - x[:, :, None, :, :8]
    compare = gap.sign() * live[:, :, None]
    return (compare.sum(3) / live.sum(2, keepdim=True).clamp_min(1) * live).flatten(1, 2)


class Network(Additive):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.role = nn.Sequential(nn.Linear(9 + 8 + 1 + 64, 48), nn.SiLU(), nn.Linear(48, 24))

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        x = a[idx[:, -1], :, :140].reshape(n * 10, 10, 14)
        mem = self.encoder(x)[1][0].reshape(n, 10, 24)
        if self.mode == "peer":
            mem = mem.gather(1, peer[:, :, None].expand_as(mem))
        if self.mode == "state":
            mem = mem * 0
        scene = self.context(c)
        side = torch.arange(10, device=z.device).ge(5).float().view(1, 10, 1).expand(n, 10, 1)
        local = scene[:, None].expand(-1, 10, -1)
        position = rank(z)
        live = z[:, :, -1:].reshape(n, 2, 5, 1)
        if self.mode == "ranks":
            z = z * 0
        if self.mode == "raw":
            position = position * 0
        role = self.role(torch.cat([z, position, side, local], 2))
        aux = self.aux(torch.cat([role, mem], 2))

        def center(input_tensor):
            v = input_tensor.reshape(n, 2, 5, 24)
            mean = (v * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)
            return (v - mean) * live

        terms = (center(mem) * center(role)).sum(-1) / 24**0.5
        if not self.training and z.device.type == "cpu":
            torch.testing.assert_close(position.reshape(n, 2, 5, 8).sum(2), torch.zeros(n, 2, 8), atol=1e-6, rtol=0)
        return self.base(scene).flatten() + terms.sum((1, 2)), aux


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
