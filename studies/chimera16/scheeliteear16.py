"""Scheelite. Can friendly reports identify the player who arrives first?

Forecast hidden race outcomes using only team features as in Petalite.
No identity, location, gear or nearest-foe flag for the rival enters
the model. Alternatives are loss, self, four helpers and no contact.
A separate direct head predicts a safe screen without naming the helper.
Primary strict first named helper Brier vs reassigning steps. Silence,
prior reports, shot assignment, visual and ally movement controls.
Demo cues approximate possible reports. Development only.
"""

import numpy as np
from petaliteear16 import design as friendly
from scheelitenet16 import OUT, F, run, tensor, torch

MAIN = ("team", "wrong", "mute")
TEST = ("old", "gun", "step", "flat", "noeye", "alone", "quiet", "counts", "none", "direct", "fixed")


def path(s, k):
    return OUT / f"scheeliteear-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = friendly(z, b, k)
    if k == "fixed":
        x = x.clone()
        x[..., 7:10] = 0
        e = e.clone()
        e[..., 3] = 0
    return x, e


class Team(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.node = weight(da, 32)
        self.peer = weight(da, 24, 0.65)
        self.pair = weight(de - 1, 24, 0.65)
        self.me = weight(da, 24, 0.65)
        self.join = weight(56, 32)
        self.read = weight(24, 4, 0.45)
        self.head = weight(32, 6, 0.4)
        self.start = tensor(np.array([-3, 2.1, 0.35, -3.3], "f"))
        self.offset = tensor(np.array([-1, -2, -1.8, -2, -2.4, -3.0], "f"))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 6, device="cuda"))
        self.more = torch.nn.Parameter(torch.zeros(n, 1, 4, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        raw = x.reshape(n, b * 10, -1)
        h = F.silu(raw @ self.node)
        peer = (raw @ self.peer).reshape(n, b, 2, 1, 5, 24)
        me = (raw @ self.me).reshape(n, b, 2, 5, 1, 24)
        pair = (e[..., :-1].reshape(n, b * 50, -1) @ self.pair).reshape(n, b, 2, 5, 5, 24)
        active = x[..., -1] > 0
        ok = active.unsqueeze(4) & active.unsqueeze(3) & ~torch.eye(5, dtype=torch.bool, device="cuda")
        local = F.silu(peer + pair + me)
        other = (local * ok[..., None]).sum(4).reshape(n, b * 10, 24)
        both = F.silu(torch.cat([h, other], -1) @ self.join)
        score = F.dropout(both, 0.18, self.training) @ self.head + self.offset + self.bias
        links = F.dropout(local.reshape(n, b * 50, 24), 0.18, self.training) @ self.read + self.start + self.more
        links = links.reshape(n, b, 10, 5, 4).masked_fill(~ok.reshape(n, b, 10, 5, 1), -1e4)
        score = score.reshape(n, b, 10, 6).masked_fill(~active.reshape(n, b, 10, 1), -1e4)
        return score, links


def target(b):
    y = b["y"]
    src = (b["src"][..., None] % 5 == np.arange(5)) & y[..., 2:3]
    return np.concatenate([y[..., [0, 1, 2, 3, 4, 8]], src, src & y[..., 3:4], src & y[..., 4:5]], -1)


def objective(q, y, _):
    scores, link = q
    help, safe, late, direct = link.unbind(-1)
    named, protected, delayed = y[..., 6:].split(5, -1)
    logits = torch.cat([scores[..., :2], help], -1)
    truth = torch.cat([y[..., :2], named], -1)
    event = F.pad(logits, (0, 1)).logsumexp(-1) - (truth * logits).sum(-1)
    branch = (F.softplus(safe) * named - safe * protected + F.softplus(late) * protected - late * delayed).sum(-1)
    raw = (F.softplus(scores[..., 2:]) - scores[..., 2:] * y[..., 2:6]).sum(-1)
    named_loss = F.pad(direct, (0, 1)).logsumexp(-1) - (direct * named).sum(-1)
    return (named_loss + 0.5 * raw + (0 if Team.kind == "direct" else event + branch)).mean((1, 2)).sum()


def decode(q):
    scores, link = q
    p = F.pad(torch.cat([scores[..., :2], link[..., 0]], -1), (0, 1)).softmax(-1)[..., :7]
    secure = p[..., 2:] * link[..., 1].sigmoid()
    late = secure * link[..., 2].sigmoid()
    direct = F.pad(link[..., 3], (0, 1)).softmax(-1)[..., :5]
    return torch.cat([p, secure, late, direct, scores[..., 2:].sigmoid()], -1)


def output(b, s, k, q):
    assert q[..., :7].sum(-1).max() <= 1.000001
    assert not (q * (~b["live"])[..., None]).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Team, target, objective, decode, MAIN, TEST, design, output)
