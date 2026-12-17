"""Predict additive player terms, centered over alternative assignments within a team."""

import sys

import torch
from social16 import main
from timing16 import pack as pack
from torch import nn

PROFILE = "additive"
MODES = ("person", "peer", "uncentered", "state", "constant", "winner")


class Network(nn.Module):
    def __init__(self, n, width, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.GRU(14, 24, batch_first=True)
        self.context = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.base = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
        self.role = nn.Sequential(nn.Linear(9 + 1 + 64, 48), nn.SiLU(), nn.Linear(48, 24))
        self.aux = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 4))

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
        if self.mode == "constant":
            local = local * 0
        role = self.role(torch.cat([z, side, local], 2))
        aux = self.aux(torch.cat([role, mem], 2))
        live = z[:, :, -1:].reshape(n, 2, 5, 1)
        v = mem.reshape(n, 2, 5, 24)
        mean = (v * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)
        if self.mode != "uncentered":
            v = v - mean
        terms = (v * live * role.reshape_as(v)).sum(-1) / 24**0.5
        if not self.training and z.device.type == "cpu" and self.mode != "uncentered":
            torch.testing.assert_close((v * live).sum(2), torch.zeros_like(mean.squeeze(2)), atol=1e-5, rtol=0)
        base = self.base(scene).flatten()
        if not self.training and self.mode == "person":
            weights = role.reshape_as(v)
            avg = (weights * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)
            centered = (v * live * (weights - avg)).sum(-1) / 24**0.5
            self.decomposition = torch.cat([base[:, None], terms.flatten(1), centered.flatten(1)], 1)
        return base + terms.sum((1, 2)), aux


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, audit="--audit" in sys.argv, variant=sys.modules[__name__])
