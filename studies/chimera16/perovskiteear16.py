"""Perovskite. Can the friendly team name a starter before combat resumes?

Fit a separate six-way race for each side at every pause. A friendly
starter fired the only player's shot at the first action. A rival,
a tie or no unique starter goes to the residual. Use shared friendly
equipment, movement, personal shots, friendly spacing, and potential
anonymous sound and screen cues. No opposing positions or identifiers
enter. Predict the friendly starter, a starter following one quiet
second, and whether the starter becomes the next gun killer or victim.
Primary first quiet starter vs direct-only. Lull and clear are external
spectator diagnostic cuts, never friendly inputs. Development only.
"""

import numpy as np
from apatiteear16 import design as base
from diasporeear16 import Ear, F, run, torch
from diasporeear16 import design as equipped
from lazulitescore16 import brier
from perovskitefire16 import truth
from perovskitefit16 import Results, forecasts

MAIN = ("listen", "direct", "mute")
TEST = ("noeye", "none", "gun", "step", "wrong", "fixed", "alone", "nohistory", "swap", "empty", "straight")


def design(z, b, k):
    if k != "mute":
        return equipped(z, b, k)
    x, e = equipped(z, b, "none")
    a, _ = base(z, b, "mute")
    # Muting both families also zeroes the eye estimate in the
    # inherited none control. Restore that one friendly field.
    x[..., 11] = a[..., 11]
    return x, e


def target(b):
    y = truth(b).reshape(-1, 2, 5, 9)
    time = np.searchsorted((15, 63, 320), b["action"])[:, None, None, None] == np.arange(3)
    return np.concatenate([time & y[..., j, None] for j in (0, 2, 4)] + [y[..., [0, 1, 2, 4]]], -1)


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(
            [-3.1, -3.6, -3.4] + [-0.7] * 3 + [-1.5] * 3 + [-2.4, -4.0, -3.4, -4.3], device="cuda"
        )

    def forward(self, x, e):
        q = super().forward(x, e)
        return q.reshape(*q.shape[:2], 2, 5, 13)


def objective(q, y, _):
    shot, kill, hurt = q[..., :9].split(3, -1)
    event, won, lost = y[..., :9].split(3, -1)
    h = event.sum(3)
    law = F.pad(shot, (0, 0, 0, 1)).logsumexp(3)
    clock = (law * (1 - h.cumsum(-1) + h)).sum(-1) - (event * shot).sum((3, 4))
    mass = torch.logsumexp(torch.stack([kill, hurt, hurt * 0], -1), -1)
    role = (mass * event - kill * won - hurt * lost).sum((3, 4))
    d = q[..., 9:]
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(3) - (d * y[..., 9:]).sum(3)).sum(-1)
    return (0.37 * raw + (0 if Team.kind == "direct" else clock + role)).mean((1, 2)).sum()


def decode(q):
    shot, kill, hurt = q[..., :9].split(3, -1)
    h = F.pad(shot, (0, 0, 0, 1)).softmax(3)
    event = h[..., :5, :] * F.pad(h[..., 5:, :2].cumprod(-1), (1, 0), value=1.0)
    role = torch.stack([kill, hurt, hurt * 0], -1).softmax(-1)
    p = torch.stack([event.sum(-1), event[..., 2], (event * role[..., 0]).sum(-1), (event * role[..., 1]).sum(-1)], -1)
    return torch.cat([p, F.pad(q[..., 9:], (0, 0, 0, 1)).softmax(3)[..., :5, :]], -1)


def metrics(b, q, k):
    assert not (q * ~b["live"].reshape(len(q), 2, 5, 1)).any()
    assert q.sum(2).max() < 1.0001
    p = q[..., 4:] if k == "direct" else q[..., :4]
    actual = truth(b).reshape(len(q), 2, 5, 9)[..., [0, 1, 2, 4]]
    d = p - actual
    result = {name: brier(d[..., j]).mean(1) for j, name in enumerate(("start", "quiet", "kill", "victim"))}
    result["event"] = (d[..., 1].sum(2) ** 2).mean(1)
    return result


def extra(z, b, s):
    if s != "strict":
        return {}
    pred = forecasts(b, "fire").reshape(len(b["u"]), 2, 5, -1)[..., [0, 1, 2, 4]]
    return dict(observer=metrics(b, pred, "observer"))


if __name__ == "__main__":
    out = Results("ear", MAIN[0], metrics)
    run(Team, target, objective, decode, MAIN, TEST, design, out, short=True)
    out.finish(extra)
