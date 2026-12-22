"""Zunyite. Which teammate or opponent can take the second kill?

Model all ordered first and second gun deaths. In addition to the
identity effects in Chrysoberyl, learn from the four directed duels
linking the two pairs. Score the next killer against the opposite
member of the opening pair in both directions. Do likewise with the
next victim. Use separate weights if the second killer is a rival.
Zero-initialized readout keeps the same backbone and seed as the
uncoupled Perovskite race. Compare a branch without these corrections,
one restricted to the links involving the first victim and one using
only the first killer. Primary strict first-pause second pair Brier
vs no correction. All losses and holdouts development only.
"""

import numpy as np
from cassiteritenext16 import event
from chrysoberylpool16 import OUT, F, Link, branch, run, target, torch
from chrysoberylpool16 import objective as loss
from lazulitescore16 import brier
from perovskitefire16 import design

MAIN = ("cross", "plain", "direct")
TEST = ("killer", "victim", "distinct", "still", "silent", "veil", "swap", "alone", "nohistory")


def path(s, k):
    return OUT / f"zunyitepool-{s}-{k}-local.npz"


def indices():
    k = np.arange(50) // 5
    v = np.arange(50) % 5 + 5 * (k < 5)
    i, j = k[:, None], v[:, None]
    ally = i // 5 == k // 5
    opp = np.where(ally, j, i)
    friend = np.where(ally, i, j)

    def pair(s, t):
        assert np.all(s // 5 != t // 5)
        return 5 * s + t % 5

    return (
        np.stack([pair(k, opp), pair(opp, k), pair(v, friend), pair(friend, v)], 2) * 8
        + np.arange(4)
        + 4 * (~ally)[..., None]
    )


class Bridge(Link):
    def __init__(self, n, da, de):
        Link.kind = Bridge.kind
        super().__init__(n, da, de)
        self.index = torch.tensor(indices(), device="cuda")
        self.connect = torch.nn.Parameter(torch.zeros(n, 32, 8, device="cuda"))
        valid = torch.ones(8, device="cuda")
        if self.kind == "killer":
            valid[[0, 1, 6, 7]] = 0
        if self.kind == "victim":
            valid[[2, 3, 4, 5]] = 0
        if self.kind in ("plain", "direct"):
            valid *= 0
        self.valid = valid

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
        links = h.reshape(n, b * 50, 32) @ self.connect * self.valid
        return q, self.tags, team.reshape(n, b, 2, 6), links.reshape(n, b, 400), self.index


def adjust(links, index, tags, first=None):
    n, b = links.shape[:2]
    if first is None:
        value = links[:, :, index].sum(-1)
        match = tags[..., :2]
    else:
        which = first.argmax(2)
        pos = index[which].reshape(n, b, 200)
        value = links.gather(2, pos).reshape(n, b, 50, 4).sum(-1)
        match = tags[which][..., :2]
    if Bridge.kind == "distinct":
        value = value * (1 - match.sum(-1))
    return value


def objective(out, y, k):
    q, tags, team, links, index = out
    change = adjust(links, index, tags, y[..., 3])
    proposal = torch.cat([q[..., :6], q[..., 6:7] + change[..., None], q[..., 7:]], -1)
    return loss((proposal, tags, team), y, k)


def decode(out):
    q, tags, team, links, index = out
    h = F.pad(q[..., :3], (0, 0, 0, 1)).softmax(2)
    p = h[..., :50, :] * F.pad(h[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)
    scores = branch(q, q, tags) + adjust(links, index, tags)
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
    allied = joint * tags[..., 2]
    repeat = joint * tags[..., 0]
    traded = (joint * tags[..., 1]).sum(2) * q[..., 10].sigmoid()
    edges = [first, joint.sum(2), traded, repeat.sum(2), (allied - repeat).sum(2), (joint - allied).sum(2)]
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
            *edges,
        ],
        -1,
    ).clamp(0, 1)


TASK = ("first_pair", "second_pair", "trade", "repeat", "teammate", "response_pair")


def output(b, s, k, q):
    flags = event(b)["y"]
    p = q[:, 15:].reshape(len(q), len(TASK), 50)
    assert not (p * ~b["possible"][:, None]).any()
    np.testing.assert_allclose(p[:, 3:].sum(1), p[:, 1], atol=1.0e-6)
    assert (p[:, 2] <= p[:, 5] + 1.0e-5).all()
    assert (p[:, 1].sum(1) <= p[:, 0].sum(1) + 1.0e-5).all()
    y = np.stack(
        [b["y"][..., 0], flags[..., 0], flags[..., 1], flags[..., 5], flags[..., 2] & ~flags[..., 5], flags[..., 3]], 1
    )
    errors = brier(p.astype(float) - y)
    q = q[:, :15]
    assert (q[:, 4:6] <= q[:, :2] + 1.0e-5).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"), errors=errors)


if __name__ == "__main__":
    run(Bridge, target, objective, decode, MAIN, TEST, design, output, short=True)
