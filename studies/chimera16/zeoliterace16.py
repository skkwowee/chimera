"""Zeolite. Reverse or couple the damage and group forecasts.

Reverse chooses the timing and opponents first, then estimates
the probability of every set of shooters given that choice. Joint
normalizes the 32 by 51 products at once. Use identical pair and
group potentials, actor and count offsets, early non-shooter penalty
and fate terms to Squad. No_prior removes the early penalty from
Joint. Flat drops the firing supervision and directly scores the
351 outcomes per team with centered fate contrasts, with independent firing scores left untrained.
Only use Flat for the marginal damage and win metrics.
"""

import torch
from torch.nn import functional as F
from zeolitenet16 import OUT, Squad, run

MAIN = ("reverse", "joint")
TEST = ("no_prior", "flat")


def path(s, key):
    return OUT / f"zeoliterace-{s}-{key}-local.npz"


class Race(Squad):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        if key == "no_prior":
            self.penalty.zero_()

    def joint(self, out):
        law, onset, adjust, fate, value = out
        pair = F.pad(onset.flatten(-2), (0, 1))
        base = law[..., None] + F.pad(adjust.flatten(-2), (0, 1))
        if self.key == "reverse":
            return pair[..., None, :].log_softmax(-1) + base.log_softmax(-2)
        if self.key == "flat":
            return pair[..., None, :].log_softmax(-1) + law[..., None]
        total = pair[..., None, :] + base
        return total.flatten(-2).log_softmax(-1).view_as(total)

    def forward(self, *args):
        law, onset, adjust, fate, value = super().forward(*args)
        if self.key == "flat":
            scale = -fate.mean(-1)
            onset = onset + scale - 2.5
        return law, onset, adjust, fate, value

    def loss(self, out, y, actor, hit, live, op):
        def pick(q, j):
            return q.gather(-1, j[..., None]).squeeze(-1)

        law, onset, adjust, fate, value = out
        if self.key == "flat":
            lp = pick(F.pad(onset.flatten(-2), (0, 1)).log_softmax(-1), hit // 7)
        else:
            lp = pick(self.joint(out).flatten(-2), actor * 51 + hit // 7)
        lp = lp + (hit < 350) * pick(fate.flatten(3), hit.clamp_max(349))
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return (-lp.sum(2) + 0.4 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        joint = self.joint(out).exp()
        fate = out[3]
        value = out[4]
        group = torch.stack([joint[:, :, :, self.count == k].sum(3) for k in range(6)], 3)
        prob = group[..., :50, None] * fate.exp().flatten(3, 4).unsqueeze(3)
        parts = torch.cat([prob.flatten(-2), group[..., 50:]], -1)
        on = self.sets.repeat_interleave(5, 1).repeat(1, 2)
        shooter = (joint[..., :50] * on).sum(3)
        return torch.cat(
            [parts.flatten(2), joint.sum(-1).flatten(2), shooter.flatten(2), value.sigmoid()[..., None]], -1
        )


if __name__ == "__main__":
    run(MAIN, TEST, path, Race)
