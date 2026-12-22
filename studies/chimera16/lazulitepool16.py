"""Lazulite. Price a five-second change in team numbers.

Encode the 50 potential kill edges and pool by attacking team. Forecast
the first pair in three bins and a T gain, CT gain or neither given
each pair and time. Unresolved kills have a separate outcome head.
Direct net and win heads share the same pooled representation. Use
training labels for the conditional price loss and integrate predictions
over all possible differential outcomes at inference. No post-read
information enters the model. Primary first preplant net Brier vs the
direct head. Development spectator only.
"""

import numpy as np
from lazulitenet16 import OUT, F, inputs, run, torch
from lazulitescore16 import net

MAIN = ("pool", "still", "direct")
TEST = ("alone", "silent", "rotate", "inactive", "veil", "local", "flat", "basic", "no_price")


def path(s, k):
    return OUT / f"lazulitepool-{s}-{k}-local.npz"


class Pool(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.actor = weight(da, 32)
        self.duel = weight(de - 1, 32)
        self.local = weight(32, 9, 0.4)
        self.team = weight(128, 32, 0.65)
        self.out = weight(32, 8, 0.45)
        self.ctx = weight(32, 9, 0.3)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 9, device="cuda"))
        self.extra = torch.nn.Parameter(torch.zeros(n, 1, 8, device="cuda"))
        self.init = torch.tensor([-5.0, -4.0, -4.0, 1.3, 1.6, 1.9, -1.7, -1.9, -2.1], device="cuda")
        self.prior = torch.tensor([-3.7, -0.6, 0.0, 1.0, -1.0, 0.0, -1.0, -1.0], device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        actor = (x.reshape(n, b * 10, -1) @ self.actor).reshape(n, b * 10, 1, 32)
        duel = (e[..., :-1].reshape(n, b * 50, -1) @ self.duel).reshape(n, b * 10, 5, 32)
        mask = e[..., -1:].reshape(n, b, 2, 25, 1) > 0
        h = F.silu(actor + duel).reshape(n, b, 2, 25, 32) * mask
        summary = torch.cat([h.sum(3) / 5, h.amax(3)], -1)
        both = torch.cat([summary, summary.flip(2)], -1).reshape(n, b * 2, 128)
        state = F.dropout(F.silu(both @ self.team), 0.15, self.training)
        other = (state @ self.ctx).reshape(n, b, 2, 1, 9)
        edges = F.dropout(h.reshape(n, b * 50, 32), 0.14, self.training) @ self.local + self.bias + self.init
        edge = edges.reshape(n, b, 2, 25, 9) + (other * 0 if self.kind == "local" else other)
        side = (state @ self.out + self.extra + self.prior).reshape(n, b, 2, 8)
        return edge.masked_fill(~mask, -1.0e4).reshape(n, b, 50, 9), side


def target(b):
    bucket = np.searchsorted([63, 192, 320], b["lag"])[:, None, None] == np.arange(3)
    event = np.concatenate([bucket * b["y"][..., i : i + 1] for i in (0, 3, 6)], -1)
    return np.c_[event.reshape(len(event), -1), net(b), b["win_t"]]


def heads(team):
    a, c = team.unbind(2)
    prices = torch.stack([a[..., 3] - c[..., 4], a[..., 4] - c[..., 3], a[..., 5] - c[..., 5]], -1)
    win = a[..., 2] - c[..., 2]
    return prices, win


def objective(q, y, _):
    e, team = q
    n, b = e.shape[:2]
    event = y[..., :450].reshape(n, b, 50, 9)
    pair = event[..., :3]
    hit = pair.sum(2)
    raw = e[..., :3]
    t = F.pad(raw, (0, 0, 0, 1)).logsumexp(2)
    wait = (
        F.pad(raw.flatten(-2), (0, 1)).logsumexp(-1)
        if Pool.kind == "flat"
        else (t * (1 - hit.cumsum(-1) + hit)).sum(-1)
    )
    clock = wait - (pair * raw).sum((2, 3))
    keep, lose = e[..., 3:6], e[..., 6:]
    den = torch.logsumexp(torch.stack([keep, lose, keep * 0], -1), -1)
    follow = (den * pair).sum((2, 3)) - (e[..., 3:] * event[..., 3:]).sum((2, 3))
    result = y[..., -3:-1]
    won = y[..., -1]

    def ce(logits, truth):
        return F.pad(logits, (0, 1)).logsumexp(-1) - (logits * truth).sum(-1)

    tail = ce(team[..., 0], result) * (1 - hit.sum(-1))
    direct = ce(team[..., 1], result)
    prices, win = heads(team)
    given = (prices[..., :2] * result).sum(-1) + prices[..., 2] * (1 - result.sum(-1))
    value = F.softplus(given) - given * won + F.softplus(win) - win * won
    side = pair.reshape(n, b, 2, 75).sum(-1)
    same = event[..., 3:6].reshape(n, b, 2, 75).sum(-1)
    base = direct + 0.4 * ce(team[..., 6], side) + 0.4 * ce(team[..., 7], same)
    loss = (
        base + (0 if Pool.kind == "direct" else clock + follow + tail) + (0 if Pool.kind == "no_price" else 0.4 * value)
    )
    return loss.mean(1).sum()


def decode(q):
    e, team = q
    t = e[..., :3]
    if Pool.kind == "flat":
        p = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :150].reshape_as(t)
    else:
        h = F.pad(t, (0, 0, 0, 1)).softmax(2)
        p = h[..., :50, :] * F.pad(h[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)
    keep, lose = e[..., 3:6], e[..., 6:]
    a = torch.stack([keep, lose, keep * 0], -1).softmax(-1)

    def pair(w):
        return w.reshape(*p.shape[:2], 2, 75).sum(-1)

    inc = pair(p)
    same = pair(p * a[..., 0])
    rev = pair(p * a[..., 1]).flip(2)
    raw = F.pad(team, (0, 0, 0, 1)).softmax(2)[:, :, :2]
    score = same + rev + (1 - inc.sum(-1, keepdim=True)) * raw[..., 0]
    prices, win = heads(team)
    value = prices.sigmoid()

    def marginal(x):
        return (value[..., :2] * x).sum(-1) + value[..., 2] * (1 - x.sum(-1))

    return torch.cat(
        [
            score,
            raw[..., 1],
            inc,
            raw[..., 6],
            same,
            raw[..., 7],
            value,
            torch.stack([marginal(score), marginal(raw[..., 1]), win.sigmoid()], -1),
        ],
        -1,
    ).clamp(0, 1)


def output(b, s, k, q):
    assert q[..., :12].reshape(len(q), 6, 2).sum(2).max() <= 1.00001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Pool, target, objective, decode, MAIN, TEST, inputs, output, short=True)
