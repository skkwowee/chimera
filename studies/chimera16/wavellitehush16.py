"""Wavellite. Can we warn a full second before anyone starts firing?

Start at Variscite's active kill clocks, keep the five-second first
damage identities and seven endings, but now require no firearm
discharge or opposing gun damage by anyone in ticks 1..63. First
damage before +64 is early. Later damage with an earlier shot by any
player is active. All other first damage qualifies as clean.

Before predicts global silence then separate competitions for first
contact in the quiet and active branches. Both allow null. After
predicts the first matchup early or late, then the chance of a quiet
second given the late matchup. Both have identical individual and
global quiet supervision. Direct scores all paths in one softmax.
Primary strict comparison Before vs After on the clean directed first
damage pair and null. Development only. Shared spectator inputs.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from unakitescore16 import contacts
from variscitegate16 import Follow
from variscitenet16 import DEVICE, OUT, run, task, tensor

MAIN = ("before", "after")
TEST = ("direct",)


def path(s, key):
    return OUT / f"wavellitehush-{s}-{key}-local.npz"


def update(z, t):
    _, post = contacts(z)
    quiet = (post >= 64).all(1)
    phase = t["phase"].copy()
    phase[(phase == 2) & ~quiet] = 1
    assert not (quiet & (phase < 2)).any()
    code = np.where(phase == 3, 1050, (50 * phase + t["edge"]) * 7 + t["end"])
    assert ((code == t["code"][:, 0]) | (phase == 1)).all()
    print("global phases", np.bincount(phase[z["active"]]), flush=True)
    return dict(t, phase=phase, code=code[:, None], ready=np.c_[post >= 64, quiet])


def labels(z, v, t):
    t = update(z, t)
    y, actor, hit = task(z, v, t)
    return y, actor, torch.cat([hit, tensor(t["ready"].astype(int))], 1)


class Whole(Follow):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.server = nn.Parameter(torch.randn(n, 24, 1, device=DEVICE) * 0.07)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, device=DEVICE))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        silent = (a @ self.fire).view(n, m, 10) + 4 * self.offset
        chance = F.logsigmoid(silent.detach()).masked_fill(~live, 0).sum(-1, keepdim=True).exp()
        calm = (
            (a @ self.server).view(n, m, 10).sum(-1, keepdim=True)
            + torch.logit(chance.clamp(0.01, 0.99))
            + 4 * self.shift
        )
        extra = torch.cat((silent, calm), -1)
        raw = (h @ self.pairing).view(n, m, 50, 3, 9).transpose(2, 3)
        score = raw[..., 0] + 4 * self.bias
        sym = (score + score.index_select(-1, self.reverse))[:, :, :, :25] * 0.5
        off = ~op[:, :, None, :25]
        start = (sym + self.cost + 0.69).masked_fill(off, -1.0e4)
        if self.key == "direct":
            onset = (score + self.cost).masked_fill(~op[:, :, None], -1.0e4)
            flow = onset[..., None] + raw[..., 2:] + self.last
            return F.pad(flow.flatten(-3), (0, 1)).log_softmax(-1).unsqueeze(2), extra
        if self.key == "before":
            quick = self.onset(start[:, :, :2]) + F.logsigmoid(-calm)
            late = F.pad(start[:, :, 2], (0, 1)).log_softmax(-1) + F.logsigmoid(calm)
            first = torch.cat([quick[..., :50], late[..., :25]], -1).view(n, m, 3, 25)
            none = torch.logaddexp(quick[..., 50:], late[..., 25:])
        else:
            early = self.onset(start[:, :, :2])
            gate = sym[:, :, 2] + calm
            q = early[..., 25:50]
            first = torch.stack([early[..., :25], q + F.logsigmoid(-gate), q + F.logsigmoid(gate)], -2)
            none = early[..., 50:]
        both = torch.cat([first, first.index_select(-1, self.reverse[25:])], -1)
        who = raw[..., 1]
        direction = both + F.logsigmoid(who - who.index_select(-1, self.reverse))
        outcomes = direction[..., None] + (raw[..., 2:] + self.last).log_softmax(-1)
        return torch.cat([outcomes.flatten(-3), none], -1).unsqueeze(2), extra

    def loss(self, out, y, actor, hit, live, op):
        base = super().loss((*out[:4], out[4][..., :10], out[5]), y, actor, hit[..., :11], live, op)
        bias = F.binary_cross_entropy_with_logits(out[4][..., 10], hit[..., 11].float(), reduction="none")
        return base + bias.mean(1).sum()


if __name__ == "__main__":
    run(MAIN, TEST, path, Whole, make_task=labels)
