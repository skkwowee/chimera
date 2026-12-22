"""Cassiterite. Forecast a team's role in the next two gun kills.

Estimate the first friendly killer, victim or neither. Given that
role, forecast a new friendly killer or victim, masking the original
victim. A separate direct head forecasts both outcomes from the
same prefix. Inputs use friendly telemetry and anonymous report
estimates from Cerussite, including flags adjusted for route length.
Primary strict first second-role Brier vs direct. Development only.
"""

import numpy as np
from cassiteritenext16 import event
from cerussiteear16 import design as team
from lazulitenet16 import OUT, F, run, torch
from petaliteear16 import Ear

MAIN = ("range", "direct")
TEST = ("none", "gun", "step", "noeye", "peer", "straight", "fixed", "blind")


def path(s, k):
    return OUT / f"cassiteriteear-{s}-{k}-local.npz"


def design(z, b, k):
    # Gun and step compare dropping one extra route-based flag family.
    return team(z, b, k)


def roles(a):
    x = a.reshape(len(a), 2, 5, 5)
    return np.concatenate([x.sum(3), x.sum(2)[:, ::-1]], 2)


def target(b):
    return np.stack([roles(b["y"][..., 0]), roles(event(b)["y"][..., 0])], -1)


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor([-2.7, -3.2, 0.0, -2.6, -3.3, 0.0] * 2 + [0.0], device="cuda")
        i = torch.arange(10, device="cuda")
        same = i[:, None] % 5 == i % 5
        self.block = same & (i[:, None] >= 5)
        self.match = same & (i[:, None] < 5)

    def forward(self, x, e):
        n, b = x.shape[:2]
        p = super().forward(x, e)[..., :12].reshape(n, b, 2, 5, 2, 6).transpose(3, 4).reshape(n, b, 2, 10, 6)
        a = p[..., None, :, 1] + p[..., :, None, 2]
        if self.kind != "blind":
            a = a + self.match * p[..., None, :, 5]
        a = a.masked_fill(self.block, -1.0e4)
        return p[..., 0], a, p[..., 3:5]


def objective(q, y, _):
    p, a, d = q
    first, second = y.unbind(-1)
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(3) - (d * y).sum(3)).sum(-1)
    s = F.pad(p, (0, 1)).logsumexp(-1) - (p * first).sum(-1)
    follow = F.pad(a, (0, 1)).logsumexp(-1) - (a * second.unsqueeze(3)).sum(-1)
    loss = 0.5 * raw + (0 if Team.kind == "direct" else s + (follow * first).sum(-1))
    return loss.mean((1, 2)).sum()


def decode(q):
    p, a, d = q
    first = F.pad(p, (0, 1)).softmax(-1)[..., :10]
    next_ = (F.pad(a, (0, 1)).softmax(-1)[..., :10] * first.unsqueeze(-1)).sum(3)
    raw = F.pad(d, (0, 0, 0, 1)).softmax(3)[..., :10, :]
    return torch.cat([first, next_, raw[..., 0], raw[..., 1]], -1)


def output(b, s, k, q):
    p = q.reshape(len(q), 2, 4, 10)
    assert p.sum(-1).max() <= 1.00001
    assert (p[:, :, 1].sum(-1) <= p[:, :, 0].sum(-1) + 1e-6).all()
    assert not (p.reshape(len(q), 2, 4, 2, 5) * ~b["live"].reshape(len(q), 2, 1, 1, 5)).any()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Team, target, objective, decode, MAIN, TEST, design, output, short=True)
