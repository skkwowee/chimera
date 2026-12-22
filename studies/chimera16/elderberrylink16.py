"""Elderberry. Will a forecast viewing opportunity convert to a fight?

At a firearm kill predict the live opponent closest to a player's aim
among estimated visible opponents half a second later, or none. Then
predict the first opposing gun damage involving this player in ticks
33..128, with opponent and direction. Finally predict the player's gun
kill and all-cause death indicators over those same ticks. No positive
damage event, or simultaneous distinct first directed pairs, means null.
Late deaths use all causes. The joint law includes no live posture at
the half second in state 4. Condition on the same vs another target and
direction in training, then integrate over all possibilities at test.
The later hit and final outcome share a window. This describes a
distribution and does not order all kills after the first personal hit.

Primary is summed 11-state Brier for the late first damage contact
across all live players except the original killer. Matched drops both
intermediate dependencies, retaining auxiliary losses and player inputs.
No future action enters the fitted model at forecast time.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from elderberrynet16 import DEVICE, OUT, REV, Response, build, run, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("link", "matched")
TEST = ("quiet", "counts", "aimonly", "peer")


def path(s, key):
    return OUT / f"elderberrylink-{s}-{key}-local.npz"


def after(z, v):
    edge = v["duel"]
    time = np.concatenate([edge[:, REV].reshape(-1, 10, 5), edge.reshape(-1, 10, 5)], 2)
    earliest = time.min(2)
    chosen = np.where((time == earliest[..., None]).sum(2) == 1, time.argmin(2), 10)
    assert not ((chosen < 10) & (v["action"] == 15)).any()
    return chosen[..., None]


class Link(Response):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.exchange = nn.Parameter(torch.randn(n, 32, 2, device=DEVICE) * 0.06)
        self.boost = nn.Parameter(torch.zeros(n, 5, device=DEVICE))
        self.finish_shift = nn.Parameter(torch.zeros(n, 6, 5, device=DEVICE))
        # Per prospective screen target and follow-up direction.
        aim, hit = np.indices((6, 11))
        kind = np.where(aim == 5, 0, 1 + (hit % 5 == aim) * 2 + hit // 5)
        self.edge = tensor(kind[:, :10].copy())
        self.bin = tensor(np.where(hit == 10, 5, kind))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        act = (a @ self.action).view(n, m, 10, 16)
        eye = (h @ self.angle).view(n, m, 50).masked_fill(~op, -1e4)
        target = F.pad(eye.reshape(n, m, 10, 5) - 3.2, (0, 1))
        fate = (a @ self.fate).view(n, m, 10, 1, 4) + 7 * self.shift
        raw = (h @ self.exchange).view(n, m, 50, 2).masked_fill(~op[..., None], -1e4)
        first = raw.reshape(n, m, 10, 5, 2).transpose(-1, -2).flatten(-2) - 4.5
        shift = self.boost[:, self.edge] * 9
        if self.key == "matched":
            shift = shift * 0
        law = F.pad(first[..., None, :] + shift[:, None, None, :, :], (0, 1))
        stages = self.finish_shift * (0 if self.key in ("matched", "aimonly") else 9)
        end = core[1][..., None, 5:10] + stages[:, None, None, :, :]
        return (act, fate, target, core[1], core[2]), law, end

    def loss(self, out, y, actor, hit, live, op):
        main, law, end = out
        base = super().loss(main, y, actor[..., :4], hit, live, op)
        pair = actor[..., 4]
        aim = actor[..., 2]
        code = self.bin[aim, pair]

        def term(law, key, lab):
            logits = law.gather(-2, key[..., None, None].expand(*key.shape, 1, law.shape[-1])).squeeze(-2)
            return -logits.log_softmax(-1).gather(-1, lab[..., None]).squeeze(-1)

        add = term(law, aim, pair) + 0.58 * term(end, code, actor[..., 1])
        return base + (0.95 * add * live).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        main, law, end = out
        base = super().predict(main, offset, live, op)
        joint = main[2].softmax(-1)[..., None] * law.softmax(-1)
        probs = joint.sum(-2)
        weights = joint.flatten(-2) @ F.one_hot(self.bin.flatten(), 6).float()
        fate = (weights[..., None] * end.softmax(-1)).sum(-2)
        pair = joint[..., :5].diagonal(dim1=-2, dim2=-1).sum(-1)
        same = pair + joint[..., 5:10].diagonal(dim1=-2, dim2=-1).sum(-1)
        q = torch.cat([probs, fate, same[..., None]], -1)
        return torch.cat([base, (q * live[..., None]).flatten(2)], -1)


if __name__ == "__main__":
    run(MAIN, TEST, Link, path, build, after, 891)
