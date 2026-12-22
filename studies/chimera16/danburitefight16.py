"""Danburite. Race to the first preplant gun casualty and the reply.

Predict first victim at 0..0.5, 0.5..2, 2..4 and 4..8 seconds with
a no-casualty option at each step. If no one falls to opposing gunfire
before plant and by +8s, split into plant, terminal T, terminal CT
and unresolved at +8. Earlier plants remove the round from gun risk
in labels but remain part of the no-casualty mass throughout training.
Resolve trades within 96 ticks. Price the four terminal results for
each victim and reply outcome, and possible outcomes for the four
null classes. Compare a direct victim/reply and direct state head.
Primary strict first preplant untraded-victim Brier including none.
Development only.
"""

import numpy as np
from danburitenet16 import OUT, F, Shared, run, states, tensor, torch

MAIN = ("reply", "pool", "empty")
TEST = ("direct", "silent", "rotate", "inactive", "still", "shift", "freeze", "alone", "veil", "peer", "flat")


def path(s, k):
    return OUT / f"danburitefight-{s}-{k}-local.npz"


class Fight(Shared):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)

        def weight(i, j, size=0.4):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (size / i**0.5))

        self.actor = weight(24, 24, 1.0)
        self.team = weight(32, 48, 0.6)
        self.risk = weight(24, 18)
        self.teamhead = weight(32, 13)
        self.personal = torch.nn.Parameter(torch.zeros(n, 1, 1, 18, device="cuda"))
        self.response = torch.nn.Parameter(torch.zeros(n, 1, 13, device="cuda"))
        self.start = tensor(np.array([-3.6, -3.0, -3.0, -3.0, -2.0, -2.0, -2.0, -2.0, -2.0, -4.0] + [0.0] * 8, "f"))
        self.other = tensor(np.array([-2.0, -4.0, -4.0, 0.0] * 2 + [0.0] * 5, "f"))

    def forward(self, x, e):
        h, full, live = self.hidden(x, e)
        n, b = x.shape[:2]
        f = F.dropout(full, 0.2, self.training)
        direct = (f @ self.head).reshape(n, b, 2, 4).mean(2) + self.bias[:, 0]
        person = (h.reshape(n, b * 20, 24) @ self.actor).reshape(n, b, 2, 2, 5, 24)
        team = (full @ self.team).reshape(n, b, 2, 2, 1, 24)
        if self.kind == "pool":
            team = team.mean(3, keepdim=True)
        a = F.silu(person + team).mean(2).reshape(n, b * 10, 24)
        z = (F.dropout(a, 0.12, self.training) @ self.risk).reshape(n, b, 10, 18) + self.personal + self.start
        o = (f @ self.teamhead).reshape(n, b, 2, 13).mean(2) + self.response + self.other
        return z.masked_fill(~live[:, :, 0], -1e4), o, direct


def branches(out):
    z, o, d = out
    n, b = z.shape[:2]
    t = z[..., :4].transpose(-2, -1)
    if Fight.kind == "flat":
        a = F.pad(t.flatten(-2), (0, 1)).log_softmax(-1)
        step = a[..., :40].reshape(n, b, 4, 10)
        wait = a[..., 40:]
    else:
        hazard = F.pad(t, (0, 1)).log_softmax(-1)
        survival = F.pad(hazard[..., 10].cumsum(-1), (1, 0))
        step = hazard[..., :10] + survival[..., :4, None]
        wait = survival[..., 4:]
    ret = z[..., 4:8].transpose(-2, -1)
    rest = wait + o[..., :4].log_softmax(-1)
    event = torch.cat([z[..., 8:10].flatten(-2), o[..., 4:8]], -1)
    price = z[..., 10:].reshape(n, b, 20, 4)
    first = F.pad(o[..., 8:9], (0, 1)).log_softmax(-1)
    blank = F.pad(first, (0, 2))
    pending = o[..., 9:].log_softmax(-1)
    return step, ret, rest, event, d, price.log_softmax(-1), blank, pending


def objective(q, y, _):
    step, ret, rest, event, d, price, blank, pending = branches(q)
    labels = y[..., :40].reshape_as(step)
    trade = y[..., 40:50]
    fate = y[..., 50:74]
    result = y[..., 74:]
    race = -(step * labels).sum((2, 3)) - (rest * fate[..., 20:]).sum(-1)
    back = ((F.softplus(ret) - ret * trade[:, :, None]) * labels).sum((2, 3))
    cond = (price * fate[..., :20, None]).sum(2) + blank * fate[..., 20:21] + pending * fate[..., 23:]
    follow = -(cond * result).sum(-1)
    simple = -(event.log_softmax(-1) * fate).sum(-1) - (d.log_softmax(-1) * result).sum(-1)
    return (simple + (0 if Fight.kind == "direct" else race + back + follow)).mean(1).sum()


def decode(q):
    step, ret, rest, event, d, price, blank, pending = branches(q)
    prob = step.exp()
    traded = prob * ret.sigmoid()
    risks = torch.stack([prob - traded, traded], -1).sum(2).flatten(-2)
    zeros = rest.exp()
    fate = torch.cat([risks, zeros], -1)
    mass = (price.exp() * risks[..., None]).sum(2)
    mass = mass + F.pad(blank[..., :2].exp() * zeros[..., :1], (0, 2))
    mass = mass + F.pad(zeros[..., 1:3], (2, 0)) + pending.exp() * zeros[..., 3:]
    return torch.cat([fate, event.softmax(-1), mass, d.softmax(-1), prob.flatten(-2), traded.flatten(-2)], -1)


def target(b):
    phase = np.searchsorted([31, 127, 255], b["delay"])
    at = np.eye(4)[phase]
    slot = b["victim"]
    time = (at[:, :, None] * slot[:, None]).reshape(len(slot), 40)
    reply = b["trade"]
    fate = np.stack([slot * ~reply, slot * reply], -1).reshape(len(slot), 20)
    return np.c_[time, reply, fate, b["null"], states(b)]


def output(b, s, k, q):
    for a in (q[:, :24], q[:, 24:48], q[:, 48:52], q[:, 52:56]):
        np.testing.assert_allclose(a.sum(1), 1.0, atol=2.0e-6)
    assert (q[:, 96:] <= q[:, 56:96] + 1e-6).all()
    assert not (q[:, :20].reshape(len(q), 10, 2) * (~b["live"])[..., None]).any()
    np.savez(path(s, k), u=b["u"], pred=q)


if __name__ == "__main__":
    run(Fight, objective, decode, MAIN, TEST, target, output)
