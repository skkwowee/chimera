"""Quartz. Price the next eight seconds of setbacks and recoveries.

Each side has a distribution over loss paths. Train a conditional
T-win likelihood given each side's observed path, sharing a base
value logit, and integrate over both separately at inference. Average
their win estimates. Both paths include a no-loss class. Outcome
removes actor effects. Baseline removes all conditional terms while
keeping trajectory supervision. Primary matched all-clock strict win
Brier, Trajectory versus Baseline. All data development only.
"""

import torch
from quartznet16 import DEVICE, OUT, Relay, run
from torch import nn
from torch.nn import functional as F

MAIN = ("trajectory", "baseline")
TEST = ("outcome", "still")


def path(s, key):
    return OUT / f"quartzwin-{s}-{key}-local.npz"


class Pricing(Relay):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.cause = nn.Parameter(torch.randn(n, 10, 16, device=DEVICE) * 0.03)
        self.table = nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 8, device=DEVICE))
        self.side = torch.tensor([1.0, -1.0], device=DEVICE).view(1, 1, 2, 1, 1, 1)
        self.change = torch.tensor([-0.95, -0.65, 0.25, 0.2, -0.9, -0.6, 0.2, 0.15], device=DEVICE)

    def forward(self, x, e, z, live, op, offset):
        law, hp, role, unit, _, value = super().forward(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        raw = (unit.flatten(1, 2) @ self.cause).view(n, m, 2, 5, 16)
        victim, gun = raw.chunk(2, -1)
        attacker = F.pad(gun.flip(2), (0, 0, 0, 1))
        match = victim.unsqueeze(4) + attacker.unsqueeze(3)
        shift = self.change + 5 * self.table + match * (self.key != "outcome")
        delta = F.pad((shift * self.side).flatten(-3), (0, 1))
        conditional = value[:, :, None, None] + delta * (self.key != "baseline")
        return law, hp, role, unit, conditional, value

    def loss(self, out, y, actor, hit, live, op):
        aux = super().loss(out, y, actor, hit, live, op)
        price = out[4].gather(-1, hit[..., None]).squeeze(-1)
        goal = y[..., None].float().expand_as(price)
        return aux + 1.35 * F.binary_cross_entropy_with_logits(price, goal, reduction="none").mean((1, 2)).sum()

    def predict(self, out, offset, live, op):
        law = out[0].exp()
        p = (law * out[4].sigmoid()).sum(3).mean(2)
        return torch.cat([law.flatten(2), p[..., None]], 2)


if __name__ == "__main__":
    run(MAIN, TEST, path, Pricing)
