"""Chrysoberyl. Integrate two successive gun duels into a player gain.

Augment Cassiterite's 50-by-50 transition with a conditional distribution
over five-second casualty margins. Given a first killer, distinguish no
unique second kill, an allied follow-up and an opposing answer. Predict
which team gains a player and whether it held a positive casualty margin
at every tick from +3 to +5 s. Counts freeze at round end. Marginalize
all possible initial kills, times and continuations. Unresolved first
kills have a learned residual. Explicit direct-only and first-only
conversion controls. Primary strict first net Brier vs first-only.
Development only. All inputs are from the same spectator pause.
"""

import numpy as np
from cassiteritenext16 import OUT, Chain, F, branch, design, run, torch
from cassiteritenext16 import objective as previous
from cassiteritenext16 import target as labels
from lazulitescore16 import net

MAIN = ("link", "first", "direct")
TEST = ("blank", "solo", "wrong", "still", "silent", "rotate", "inactive", "veil", "alone", "blind")


def path(s, k):
    return OUT / f"chrysoberylpool-{s}-{k}-local.npz"


def durable(b):
    d = b["d"]
    sign = np.where(np.arange(10) < 5, -1, 1)
    times = np.column_stack([np.full(len(d), 192), d.clip(192, 320)])
    gap = ((d[:, None, :] <= times[:, :, None]) * sign).sum(-1)
    held = np.column_stack([gap.min(1) > 0, gap.max(1) < 0])
    assert (held <= net(b)).all()
    return held


def target(b):
    start = labels(b)
    extra = np.column_stack([net(b), durable(b), b["win_t"]])
    return np.concatenate([start, np.broadcast_to(extra[:, None], (*start.shape[:2], 5))], -1)


class Link(Chain):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        Chain.kind = Link.kind
        self.offset[26:38] = torch.tensor(
            [4.0, 4.0, -1.4, -2.0, -2.0, -1.4, 1.0, 1.0, 0.1, -0.9, -0.9, -0.6], device="cuda"
        )
        if self.kind == "first":
            self.offset[26:38] = torch.tensor([1.6] * 3 + [-1.8] * 3 + [0.7] * 3 + [-1.0] * 3, device="cuda")
        self.extra = torch.nn.Parameter(torch.randn(n, 128, 24, device="cuda") * 0.055)
        self.side = torch.nn.Parameter(torch.randn(n, 24, 6, device="cuda") * 0.08)
        self.adjust = torch.nn.Parameter(torch.zeros(n, 1, 6, device="cuda"))
        self.prior = torch.tensor([-3.8, 0.0, -0.75, -1.65, -1.5, 0.0], device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        a = (x.reshape(n, b * 10, -1) @ self.actor).reshape(n, b * 10, 1, 32)
        u = (e[..., :-1].reshape(n, b * 50, -1) @ self.duel).reshape(n, b * 10, 5, 32)
        ok = e[..., -1:].reshape(n, b, 50, 1) > 0
        h = F.silu(a + u).reshape(n, b, 50, 32) * ok
        raw = F.dropout(h.reshape(n, b * 50, 32), 0.15, self.training) @ self.read + self.offset + self.bias
        q = raw.reshape(n, b, 50, 39).masked_fill(~ok, -1e4)
        f = h.reshape(n, b, 2, 25, 32)
        p = torch.cat([f.sum(3) / 5, f.amax(3)], -1)
        v = torch.cat([p, p.flip(2)], -1).reshape(n, b * 2, 128)
        team = F.dropout(F.silu(v @ self.extra), 0.15, self.training) @ self.side + self.adjust + self.prior
        return q, self.tags, team.reshape(n, b, 2, 6)


def objective(out, y, k):
    q, tags, team = out
    start = y[..., :12]
    first = start[..., 3]
    new = start[..., 4].sum(-1)
    rate = first.sum(-1)
    category = torch.stack([rate - new, start[..., 6].sum(-1), start[..., 7].sum(-1)], -1)
    t = y[..., 0, 12:14]
    stable = y[..., 0, 14:16]
    win = y[..., 0, 16]

    def loss(logits, truth):
        return F.pad(logits, (0, 1)).logsumexp(-1) - (logits * truth).sum(-1)

    own = first[..., :25].sum(-1, keepdim=True)

    def align(v):
        return v * own + v.flip(-1) * (1 - own)

    actual = align(t)
    fixed = align(stable)
    state = (q[..., 26:38] * first.unsqueeze(-1)).sum(2).reshape(*q.shape[:2], 4, 3)
    context = category if Link.kind != "first" else rate.unsqueeze(-1) / 3
    local = (state * context.unsqueeze(2)).sum(-1)
    extra = loss(local[..., :2], actual) * rate
    keep = (F.softplus(local[..., 2:]) * actual - local[..., 2:] * fixed).sum(-1) * rate
    fallback = (F.softplus(team[..., 1]) * t - team[..., 1] * stable).sum(-1)
    miss = (1 - rate) * (loss(team[..., 0], t) + 0.65 * fallback)
    w = team[..., 0, 5] - team[..., 1, 5]
    raw = loss(team[..., 2], t) + 0.65 * loss(team[..., 3], stable) + 0.55 * (F.softplus(w) - w * win)
    direct = raw.mean(1).sum()
    if Link.kind == "direct":
        return direct
    chain = previous((q[..., :26], tags), start, k)
    return 0.64 * chain + direct + (miss + extra + 0.65 * keep).mean(1).sum()


def decode(out):
    q, tags, team = out
    h = F.pad(q[..., :3], (0, 0, 0, 1)).softmax(2)
    p = h[..., :50, :] * F.pad(h[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)
    scores = branch(q, q, tags)
    cond = F.pad(scores[..., None] + q[..., 3:6].unsqueeze(-2), (0, 0, 0, 1)).softmax(3)
    joint = (p.unsqueeze(3) * cond[..., :50, :]).sum(-1)
    first = p.sum(-1)
    both = (joint * tags[..., 2]).sum(3)
    answer = (joint * (1 - tags[..., 2])).sum(3)
    single = (first - both - answer).clamp_min(0)
    category = torch.stack([single, both, answer], -1)
    state = q[..., 26:38].reshape(*q.shape[:3], 4, 3)
    if Link.kind == "first":
        state = state.mean(-1, keepdim=True)
    prob = F.pad(state[..., :2, :], (0, 0, 0, 1)).softmax(-2)[..., :2, :]
    stable = prob * state[..., 2:, :].sigmoid()
    raw = F.pad(team, (0, 0, 0, 1)).softmax(2)[..., :2, :]

    def sides(x):
        return x.reshape(*q.shape[:2], 2, 25).sum(-1)

    def integrate(law, index):
        avg = (category.unsqueeze(-2) * law).sum(-1)
        tail = (1 - first.sum(-1, keepdim=True)).clamp_min(0)
        residual = raw[..., 0] if index == 0 else raw[..., 0] * team[..., 1].sigmoid()
        return sides(avg[..., 0]) + sides(avg[..., 1]).flip(2) + tail * residual

    w = (team[..., 0, 5] - team[..., 1, 5]).sigmoid()
    return torch.cat(
        [
            integrate(prob, 0),
            raw[..., 2],
            integrate(stable, 1),
            raw[..., 3],
            sides(first),
            sides(both),
            sides(answer).flip(2),
            w[..., None],
        ],
        -1,
    ).clamp(0, 1)


def output(b, s, k, q):
    assert q[..., :14].reshape(len(q), 7, 2).sum(-1).max() <= 1.00001
    assert (q[:, 10:12] + q[:, 12:14][:, ::-1] <= q[:, 8:10] + 1.0e-5).all()
    assert (q[:, 4:6] <= q[:, :2] + 1.0e-5).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Link, target, objective, decode, MAIN, TEST, design, output, short=True)
