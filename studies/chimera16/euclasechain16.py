"""Euclase. Tie first positive firearm damage to a possible kill.

A gun kill by tick 48 implies a hit from that attacker by tick 48.
If the kill is later the first hit might still be early. Estimate that
fraction from relative damage logits, with separate odds for deaths
at 49 to 79 and 80 to 128. If this attacker does not kill the victim
the first hit follows a free three-way distribution. Mix by predicted
killer incidence from all 1,024 casualty sets, never the true cause.

Keep every directed edge including rare gun kills without a recorded
positive hit. Compare marginal log loss training with gradients
through the kill branch blocked, an anonymous sound ablation, and
a shared delay effect across both later intervals. All development
reads with the corresponding Euclase Ready exposure model.
"""

import numpy as np
from euclasenet16 import OUT, Ready, design, run, setup, summarize, torch

TEST = ("stop", "quiet", "pooled")


def path(s, k):
    return OUT / f"euclasechain-{s}-{k}-local.npz"


class Chain(Ready):
    def __init__(self, *args):
        super().__init__(*args)
        self.earlier = torch.nn.Parameter(torch.zeros(args[0], 1, 1, 2, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        out, cond = super().forward(x, e, z, live, op, offset)
        energy, end, turn, damage, reply, direct, win = out
        # One type of first hit per live opposing pair.
        n, m = live.shape[:2]
        dead = energy.softmax(-1) @ self.bit
        cause = end.softmax(-1) * dead[..., None]
        quick = cause[..., :5].reshape(n, m, 50)
        late = cause[..., 6:11].reshape(n, m, 50)
        middle = quick * cond[..., 3].exp().reshape(n, m, 50)
        if self.key == "stop":
            quick, late, middle = quick.detach(), late.detach(), middle.detach()
        early = quick - middle
        delay = torch.stack([middle, late], -1)
        # When the first damage tendency is stronger for the early
        # interval, also raise its odds before a subsequent kill.
        shift = self.earlier
        if self.key == "pooled":
            shift = shift.mean(-1, keepdim=True)
        theta = (2 * shift + 0.5 * (damage[..., 0:1] - damage[..., 1:2])).sigmoid()
        a = early + (delay * theta).sum(-1)
        b = (delay * (1 - theta)).sum(-1)
        floor = torch.stack([a, b, torch.zeros_like(a)], -1)
        residual = (1 - quick - late).clamp_min(0)[..., None] * damage.softmax(-1)
        total = (floor + residual).clamp_min(1.0e-9).log()
        return (energy, end, turn, total, reply, direct, win), cond


def save(t, v, p):
    out = summarize(t, v, p)
    early = out["time"][..., :3].sum(3).reshape(len(p), 50)
    cause = p[:, 1024:1144].reshape(len(p), 10, 2, 6)
    fatal = cause[..., :5].sum(2).reshape(len(p), 50)
    assert np.max(early - out["hit"][:, :, 0]) < 2e-4
    assert np.max(fatal - out["hit"].sum(2)) < 2e-4
    return out


if __name__ == "__main__":
    run(path, lambda s: ("chain",) + (TEST if s == "strict" else ()), setup, design, Chain, save)
