"""Peony. Can we learn how dangerous an opponent will be after
a hypothetical kill by learning immediate incoming fire too?

At the observation clock train on next two seconds of opposing
firearm HP received by each player. Same categories as Peony's
post-kill head including relative timing and death, without any
personal kill requirement. For simultaneous first attackers take
the lower slot. Bridge feeds the source scores, never actual
outcomes, into both future windows. Separate trains on the same
tasks but shares only the encoder. Misplaced moves immediate
scores to a different living opponent if one exists. Quiet mutes
directional sound estimates. Primary strict joint Brier for
quiet teammates of the victim versus Separate. Development only.
"""

import numpy as np
import torch
from dahliabank16 import REV
from peonynet16 import DEVICE, OUT, Chase, run, task, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("bridge", "separate")
TEST = ("quiet", "misplaced")


def path(s, key):
    return OUT / f"peonybridge-{s}-{key}-local.npz"


def immediate(z, v, t):
    y, a, c = task(z, v, t)
    incoming = t["hurt"][:, REV].reshape(-1, 10, 5)
    when = incoming.min(-1)
    slot = incoming.argmin(-1)
    dead = t["dead"] <= 128
    end = 20 + (z["remaining"][:, None] < 128).astype(int)
    label = np.where(when <= 128, slot * 4 + 2 * (when > 64) + dead, np.where(dead, 22, end))
    return y, torch.cat([a, tensor(label)[..., None]], -1), c


class Bridge(Chase):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.shot = nn.Parameter(torch.randn(n, 32, 4, device=DEVICE) * 0.06)
        self.no_hit = nn.Parameter(torch.randn(n, 24, 3, device=DEVICE) * 0.06)
        self.ring = tensor((np.arange(5)[:, None] + np.arange(1, 6)) % 5)

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]

        def pair(w, k):
            q = (h @ w).view(n, m, 50, k).masked_fill(~op[..., None], -1.0e4)
            return F.pad(q.view(n, m, 10, 5, k).transpose(-2, -1).flatten(-2) - 4.5, (0, 1))

        legal = op.view(n, m, 10, 5)
        score = (h @ self.shot).view(n, m, 10, 5, 4)
        damage = (score + self.counter).masked_fill(~legal[..., None], -1.0e4)
        miss = (a @ self.no_hit).view(n, m, 10, 3) + self.silent
        now = torch.cat([damage.flatten(-2), miss], -1).log_softmax(-1)
        if self.key == "misplaced":
            shift = legal[..., self.ring].int().argmax(-1, keepdim=True)
            idx = self.ring.expand(*legal.shape, 5).gather(-1, shift)
            score = score.gather(3, idx.expand_as(score))
        raw = (h @ self.paths).view(n, m, 10, 5, 24)
        contact = (raw[..., :2] + 4 * self.time_shift - 4.3).masked_fill(~legal[..., None], -1.0e4)
        clear = raw[..., 2:8].unflatten(-1, (2, 3)) + self.silent
        target = raw[..., 8:16].unflatten(-1, (2, 4))
        other = raw[..., 16:].unflatten(-1, (2, 4))
        other = other + 0.55 * score[..., None, :] * (self.key != "separate")
        danger = target[..., None, :] + other.transpose(3, 4).unsqueeze(3) + self.counter
        danger = danger.masked_fill(self.same | ~legal[:, :, :, None, None, :, None], -1.0e4)
        fate = torch.cat([danger.flatten(-2), clear], -1)
        start = F.pad(contact.flatten(-2), (0, 1)).log_softmax(-1)
        joint = start[..., :10, None] + fate.log_softmax(-1).flatten(-3, -2)
        law = torch.cat([joint.flatten(-2), start[..., 10:]], -1)
        return law, pair(self.events, 8), pair(self.source, 2), core[1], now, core[2]

    def loss(self, out, y, actor, hit, live, op):
        base = super().loss(out, y, actor[..., :4], hit, live, op)
        score = out[4].gather(-1, actor[..., 4:]).squeeze(-1)
        return base - 0.46 * (live * score).sum(2).mean(1).sum()


if __name__ == "__main__":
    run(MAIN, TEST, path, Bridge, make_task=immediate)
