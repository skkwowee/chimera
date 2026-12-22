"""Zunyite. Which friendly player shoots next?

Each team models a first action by one of five friendly starters, one
anonymous rival or no unique shooter, before or after a quiet second.
Given each starter, predict the next distinct friendly participant
within 1.5 s, with all intervening enemy shots counted as misses.
The anonymous rival is a prediction, never an input. Integrate without
sharing hidden sources, positions or opposing equipment between teams.
Primary first friendly teammate join vs direct-only. Development only.
"""

import numpy as np
from perovskiteear16 import Ear, F, design, run, torch
from zunyitebank16 import read
from zunyitefit16 import Results, brier, forecasts

MAIN = ("team", "direct", "mute")
TEST = ("none", "gun", "step", "wrong", "fixed", "noeye", "alone", "nohistory", "swap", "straight", "empty")
TASK = ("starter", "next", "quiet", "ally", "rival")


def target(b):
    y = read(b)["y"].reshape(-1, 2, 5, 12)[..., :5]
    early = np.broadcast_to((b["action"] < 64)[:, None, None, None], y[..., :1].shape)
    return np.concatenate([y, early], -1)


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(
            [-3.0, -3.0, -2.4, -2.6, -2.7, -2.1, 0.0, -0.3, -2.5, -3.0, -4.0, -4.6, -3.3], device="cuda"
        )
        self.mask = torch.eye(5, device="cuda").bool()

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e).reshape(n, b, 2, 5, 13)
        rival = q[..., 2:4].logsumexp(3, keepdim=True)
        early = torch.cat([q[..., :2], rival], 3)
        join = q[..., None, :, 4] + q[..., 6:7]
        join = join.masked_fill(self.mask, -1.0e4)
        choice = torch.cat([join, q[..., None, :, 5]], 3)
        answer = torch.stack([choice, choice + q[..., None, :, 7]], -1)
        return early, answer, q[..., 8:]


def objective(out, y, _):
    early, answer, d = out
    opened = y[..., 0]
    foreign = opened.flip(2).sum(3, keepdim=True)
    first = torch.cat([opened, foreign], 3)
    clock = y[..., 0, 5]
    time = torch.stack([clock, 1 - clock], -1)
    trigger = first.unsqueeze(-1) * time.unsqueeze(3)
    risk = trigger.sum(3)
    hazard = F.pad(early, (0, 0, 0, 1)).logsumexp(3)
    race = (hazard * (1 - risk.cumsum(3) + risk)).sum(3) - (trigger * early).sum((3, 4))
    score = (answer * trigger.unsqueeze(4)).sum((3, 5))
    second = F.pad(score, (0, 1)).logsumexp(-1) * first.sum(-1) - (score * y[..., 1]).sum(-1)
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(3) - (d * y[..., :5]).sum(3)).sum(-1)
    return (0.32 * raw + (0 if Team.kind == "direct" else race + second)).mean((1, 2)).sum()


def decode(out):
    early, answer, d = out
    law = F.pad(early, (0, 0, 0, 1)).softmax(3)
    p = law[..., :6, :] * F.pad(law[..., 6:, :1], (1, 0), value=1.0)
    joint = F.pad(answer, (0, 0, 0, 1)).softmax(4)[..., :5, :] * p.unsqueeze(4)
    pair = joint.sum(-1)
    seq = torch.stack(
        [p[..., :5, :].sum(-1), pair.sum(3), joint[..., 1].sum(3), pair[..., :5, :].sum(3), pair[..., 5, :]], -1
    )
    return torch.cat([seq, F.pad(d, (0, 0, 0, 1)).softmax(3)[..., :5, :]], -1)


def metrics(b, q, k):
    p = q[..., 5:] if k == "direct" else q[..., :5]
    assert not (p * ~b["live"].reshape(len(p), 2, 5, 1)).any()
    assert p.sum(2).max() < 1.0001
    if k not in ("direct", "matched", "observer"):
        np.testing.assert_allclose(p[..., 3] + p[..., 4], p[..., 1], atol=1.0e-6)
    d = p - target(b)[..., :5]
    return {name: brier(d[..., j]).mean(1) for j, name in enumerate(TASK)}


def extra(z, b, s):
    if s != "strict":
        return {}
    pred = forecasts(b, "fire").reshape(len(b["u"]), 2, 5, -1)
    return dict(observer=metrics(b, pred, "observer"))


if __name__ == "__main__":
    out = Results("ear", MAIN[0], metrics)
    run(Team, target, objective, decode, MAIN, TEST, design, out, short=True)
    out.finish(extra)
