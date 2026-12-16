"""Share player status across locations and feed forecast proximity into the winner model."""

import sys

import torch
from pairflow15 import Messages
from pairfuture15 import run, score
from pairlook15 import transform
from torch import nn
from torch.nn import functional as F


class Forecast(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.left = nn.Linear(64, 24)
        self.right = nn.Linear(64, 24)
        self.temporal = nn.Linear(16, 24)
        self.motion = nn.Sequential(nn.SiLU(), nn.Linear(24, 3))
        self.status = nn.Linear(64, 1)
        self.feedback = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 64))

    def forward(self, c, x, alive):
        e = x[:, -1, :, 76:].reshape(len(x), 10, 10, 18)
        self.edges = self.edge(e)
        self.gap = e[..., 0]
        return super().forward(c, x, alive)

    def readout(self, c, z, valid):
        motion = self.motion(self.left(z)[:, :, None] + self.right(z)[:, None] + self.temporal(self.edges))
        status = self.status(z)[:, None].expand(-1, 10, -1, -1)
        self.logits = torch.cat([F.log_softmax(motion, -1) + F.logsigmoid(-status), F.logsigmoid(status)], -1)
        near = torch.exp(-self.gap / 0.65)
        kernel = torch.stack(
            [torch.exp(-(self.gap - 0.5).clamp_min(0) / 0.65), near, torch.exp(-(self.gap + 0.5) / 0.65)], -1
        )
        future = (motion.softmax(-1) * kernel).sum(-1)
        link = self.links[None] & valid[:, None, None, :] & valid[:, None, :, None]
        mass = torch.stack([near, future - near, future * status[..., 0].sigmoid()], -1)
        summary = (mass[:, None] * link[..., None]).sum(3).transpose(1, 2).reshape(len(c), 10, 6)
        extra = self.feedback(torch.cat([summary, status[:, 0].sigmoid()], -1))
        return super().readout(c, z + extra, valid)


def check():
    model = Forecast("moving").eval()
    c = torch.randn(3, 55)
    x = torch.randn(3, 17, 10, 76)
    a = torch.rand(3, 10) > 0.3
    a[:, 0] = True
    model(*transform((c, x, a), "moving"))
    p = model.logits.exp()
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
    torch.testing.assert_close(p[..., 3], p[:, :1, :, 3].expand(-1, 10, -1))


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from pairprior15 import main

        score(transfer, "pairmass")
        main(transfer, "pairmass")
    else:
        check()
        run(transfer, "--test" in sys.argv, transform, "pairmass", Forecast)
