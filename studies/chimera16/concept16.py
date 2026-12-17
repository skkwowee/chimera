"""Pass four explicit next-window forecasts per player to the round winner model."""

import sys

import torch
from relative16 import rank
from social16 import main
from timing16 import pack as pack
from torch import nn

PROFILE = "concept"
MODES = ("person", "peer", "joint", "state", "team", "winner")


class Network(nn.Module):
    def __init__(self, n, width, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.GRU(14, 24, batch_first=True)
        self.context = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.events = nn.Sequential(nn.Linear(24 + 8 + 9 + 1 + 64, 48), nn.SiLU(), nn.Linear(48, 4))
        self.out = nn.Sequential(nn.Linear(64 + 2 * 4 * 9, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        x = a[idx[:, -1], :, :140].reshape(n * 10, 10, 14)
        mem = self.encoder(x)[1][0].reshape(n, 10, 24)
        if self.mode == "state":
            mem = mem * 0
        scene = self.context(c)
        side = torch.arange(10, device=z.device).ge(5).float().view(1, 10, 1).expand(n, 10, 1)
        position = rank(z)
        aux = self.events(torch.cat([mem, z, side, position, scene.detach()[:, None].expand(-1, 10, -1)], 2))
        p = aux.sigmoid()
        if self.mode not in ("joint", "winner"):
            p = p.detach()
        # Rotate the predicted events only, preserving each team's totals.
        if self.mode == "peer":
            p = p.gather(1, peer[:, :, None].expand_as(p))
        live = z[:, :, -1:].reshape(n, 2, 5, 1)
        mass = live.sum(2, keepdim=True).clamp_min(1)
        p = p.reshape(n, 2, 5, 4)
        if self.mode == "team":
            p = ((p * live).sum(2, keepdim=True) / mass).expand_as(p)
        # First channel contains totals. Other channels measure association with relative roles.
        role = torch.cat([z[:, :, -1:], position], 2).reshape(n, 2, 5, 9)
        agg = (p * live).transpose(-1, -2) @ role
        if not self.training and z.device.type == "cpu" and self.mode == "team":
            torch.testing.assert_close(agg[:, :, :, 1:], torch.zeros_like(agg[:, :, :, 1:]), atol=1e-6, rtol=0)
        return self.out(torch.cat([scene, agg.flatten(1)], 1)).flatten(), aux


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
