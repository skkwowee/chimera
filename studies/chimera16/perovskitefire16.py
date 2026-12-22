"""Perovskite. Which player initiates the next exchange?

Five competing hazards across all players, then condition on whether
the starter becomes the next gun killer, victim or neither. Given a
kill predict 1.5 s survival, a trade on death and the 5 s advantage.
Integrate over time. Direct heads predict each joint event without
timing supervision. Primary strict starter after a full future quiet
second vs direct on pauses with at least 16 ticks since any gunfire.
Development spectator study. No future filtering at inference.
"""

import numpy as np
from diasporefire16 import history
from diasporehit16 import design as prior
from gapfresh16 import rotate
from lazulitenet16 import F, Net, run, tensor, torch
from lazulitescore16 import brier
from perovskitebank16 import BINS, read
from perovskitefit16 import Results

MAIN = ("race", "direct", "nohistory")
TEST = ("stale", "empty", "peer", "still", "silent", "veil", "inactive", "alone", "lag", "swap", "flat")
TASK = ("start", "quiet", "kill", "late_kill", "victim", "live", "trade", "hold", "early")


def design(z, b, k):
    if k not in ("lag", "swap"):
        return prior(z, b, k)
    x, e = prior(z, b, "nohistory")
    g = history(z, b, 32 if k == "lag" else 0)[0]
    if k == "swap":
        g = g[np.arange(len(x))[:, None], rotate(b["live"])]
    t = tensor((g * b["live"][..., None]).reshape(len(x), 2, 5, -1))
    x[..., -7:] = t
    e[..., -8:-1] = t.flip(1)[:, :, None] * e[..., -1:]
    return x, e


def truth(b):
    start = read(b)["starter"]
    y = b["y"].reshape(-1, 10, 5, 8)
    kill, live, trade, hold = (start & y[..., i].any(2) for i in range(4))
    victim = start & y[..., 0].reshape(-1, 2, 5, 5).any(2)[:, ::-1].reshape(-1, 10)
    late = (b["action"] >= 64)[:, None]
    return np.stack([start, start & late, kill, kill & late, victim, live, trade, hold, start & ~late], -1)


def target(b):
    t = truth(b)
    when = np.searchsorted(BINS, b["action"])[:, None, None] == np.arange(5)
    return np.concatenate([*(t[..., j, None] & when for j in [0, 2, 4, 5, 6, 7]), t], -1)


class Starter(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        off = [-4.0, -3.6, -3.6, -3.5, -2.9] + [-0.7] * 5 + [-1.4] * 5 + [1.8] * 5 + [1.4] * 5 + [1.8] * 5
        off += [-2.5, -3.7, -3.8, -4.7, -4.0, -4.0, -6.0, -4.3, -3.1]
        self.offset = torch.tensor(off, device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e).reshape(n, b, 10, 5, 39)
        # Pool logits across live threats for this starter.
        return q.logsumexp(3) - e[..., -1].reshape(n, b, 10, 5).sum(3, keepdim=True).clamp_min(1).log()


def objective(q, y, _):
    a, k, v, l, t, g = q[..., :30].split(5, -1)
    event, kill, fall, live, trade, hold = y[..., :30].split(5, -1)
    if Starter.kind == "flat":
        acc = F.pad(a.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        hit = event.sum(2)
        acc = (F.pad(a, (0, 0, 0, 1)).logsumexp(2) * (1 - hit.cumsum(-1) + hit)).sum(-1)
    clock = acc - (a * event).sum((2, 3))
    norm = torch.logsumexp(torch.stack([k, v, k * 0], -1), -1)
    role = (norm * event - k * kill - v * fall).sum((2, 3))
    tail = torch.cat([l, t, g], -1)
    at = torch.cat([kill, kill - live, kill], -1)
    branch = (F.softplus(tail) * at - tail * y[..., 15:30]).sum((2, 3))
    d = q[..., 30:]
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * y[..., 30:]).sum(2)).sum(-1)
    return (0.18 * raw + (0 if Starter.kind == "direct" else clock + role + 0.55 * branch)).mean(1).sum()


def decode(q):
    a, k, v, l, t, g = q[..., :30].split(5, -1)
    if Starter.kind == "flat":
        p = F.pad(a.flatten(-2), (0, 1)).softmax(-1)[..., :50].reshape_as(a)
    else:
        law = F.pad(a, (0, 0, 0, 1)).softmax(2)
        p = law[..., :10, :] * F.pad(law[..., 10:, :4].cumprod(-1), (1, 0), value=1.0)
    role = torch.stack([k, v, k * 0], -1).softmax(-1)
    kill = p * role[..., 0]
    live = kill * l.sigmoid()
    trade = (kill - live) * t.sigmoid()

    def total(x):
        return x.sum(-1)

    race = torch.stack(
        [
            total(p),
            total(p[..., 3:]),
            total(kill),
            total(kill[..., 3:]),
            total(p * role[..., 1]),
            total(live),
            total(trade),
            total(kill * g.sigmoid()),
            total(p[..., :3]),
        ],
        -1,
    )
    return torch.cat([race, F.pad(q[..., 30:], (0, 0, 0, 1)).softmax(2)[..., :10, :]], -1)


def metrics(b, q, k):
    assert not (q * ~b["live"][..., None]).any()
    p = q[..., 9:] if k == "direct" else q[..., :9]
    assert p.sum(1).max() < 1.0001
    if k != "direct":
        np.testing.assert_allclose(p[..., 1] + p[..., 8], p[..., 0], atol=1.0e-6)
        assert (p[..., 5] + p[..., 6] <= p[..., 2] + 1.0e-6).all()
    d = p - truth(b)
    result = {name: brier(d[..., j]) for j, name in enumerate(TASK)}
    result["quiet_event"] = d[..., 1].sum(1) ** 2
    result["quiet_team"] = brier(d[..., 1].reshape(len(d), 2, 5).sum(2))
    return result


if __name__ == "__main__":
    out = Results("fire", MAIN[0], metrics)
    run(Starter, target, objective, decode, MAIN, TEST, design, out, short=True)
    out.finish()
