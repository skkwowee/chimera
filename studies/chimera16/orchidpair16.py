"""Orchid. Does separating a player's first exchange into reciprocal
and nonreciprocal paths help? Reciprocal means the same directed
exchange opens both players' future gun HP sequences at this tick.
A different earlier exchange or unresolved tie on the other end
counts as nonreciprocal. Marginalize the extra label for scoring.
Primary quiet full joint Brier versus parallel supervision.
"""

import numpy as np
import torch
from orchidnet16 import DEVICE, OUT, ExchangePath, run, task
from torch import nn
from torch.nn import functional as F

MAIN = ("coupled", "parallel")
TEST = ()


def path(s, key):
    return OUT / f"orchidpair-{s}-{key}-local.npz"


def paired(z, v, t):
    y, a, _ = task(z, v, t)
    opp = t["opp"]
    row = np.arange(len(opp))[:, None]
    mutual = t["contact"] & t["contact"][row, opp] & (t["opp"][row, opp] == np.arange(10))
    assert np.all(t["opening"][mutual] == t["opening"][row, opp][mutual])
    assert np.all((t["kind"][mutual] == 0) != (t["kind"][row, opp][mutual] == 0))
    print("mutual", mutual.sum(), flush=True)
    code = t["code"] * 2 + mutual
    return y, a, torch.as_tensor(code, device=DEVICE, dtype=torch.long)


class Paired(ExchangePath):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.link = nn.Parameter(torch.randn(n, 32, 6, device=DEVICE) * 0.06)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 1, 6, 6, device=DEVICE))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.exchange).view(n, m, 10, 5, 18)
        start, ending, sensitivity = raw.chunk(3, -1)
        contact = (start + 4 * self.baseline - 4.25).masked_fill(~op.view(n, m, 10, 5, 1), -1.0e4)
        scale = 1 + 0.5 * torch.tanh(sensitivity[..., None, :])
        fate = ending[..., None, :] + self.cost + scale * (self.direction - self.cost + 6 * self.conversion)
        earlier = (h @ self.link).view(n, m, 10, 5, 6) - 2.8
        link = F.pad(earlier[..., None], (0, 1)).log_softmax(-1)
        joint = torch.stack([fate + 5 * self.shift * (self.key == "coupled"), fate], -1).log_softmax(-2)
        choice = F.pad(contact.flatten(-2), (0, 1)).log_softmax(-1)
        p = choice[..., :30, None, None] + (link[..., None, :] + joint).flatten(-4, -3)
        return torch.cat([p.flatten(-3), choice[..., 30:]], -1)

    def predict(self, out, offset, live, op):
        q = out[0].exp() * live[..., None]
        p = torch.cat([q[..., :360].unflatten(-1, (180, 2)).sum(-1), q[..., 360:]], -1)
        return torch.cat([p.flatten(2), out[-1].sigmoid()[..., None]], -1)


if __name__ == "__main__":
    run(MAIN, TEST, path, Paired, make_task=paired)
