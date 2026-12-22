"""Zunyite. Which second player joins a firefight within 1.5 s?

Model time and identity of the sole first shooter. Conditional on
each starter and time, score every other shooter. Opposing candidates
can be paired with the starter via directed duel scores. Teammates
can share a likely target. Then predict whether the second shooter
delivers the first gun HP loss or first kill, survives the trade
window, gets traded, retains a gain or kills the starter. Sum over
possible origins before scoring. Primary strict first read, second
player after a quiet second vs direct-only. Development spectator.
"""

import numpy as np
from perovskitefire16 import F, Net, brier, design, run, torch
from zunyitebank16 import BINS, TASK, read
from zunyitefit16 import Results

MAIN = ("relay", "direct", "blind")
TEST = ("still", "silent", "veil", "swap", "lag", "alone", "nohistory", "empty", "inactive")


def target(b):
    y = read(b)["y"]
    clock = np.searchsorted(BINS, b["action"])[:, None, None] == np.arange(4)
    return np.concatenate([clock & y[..., :1], y], -1)


class Relay(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        i = torch.arange(10, device="cuda")
        self.ally = i[:, None] // 5 == i // 5
        self.diag = i[:, None] == i
        off = [-3.8, -3.5, -3.5, -3.0] + [0.0, 0.0, -0.2, -0.9] + [-2.6, -1.0, 0.0, 0.0, 0.0, 0.0]
        off += [-0.8, -0.8, 1.3, 1.9, 1.7, 0.5] + [0.0] * 7
        off += [-2.5, -3.0, -4.0, -4.7, -3.2, -4.0, -4.0, -4.3, -4.2, -6.4, -4.4, -5.6]
        self.offset = torch.tensor(off, device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        raw = super().forward(x, e).reshape(n, b, 10, 5, 39)
        q = raw.logsumexp(3) - e[..., -1].reshape(n, b, 10, 5).sum(3, keepdim=True).clamp_min(1).log()
        same = self.ally
        # Rows correspond to starter i, columns to follower j. Align
        # each enemy's pair score with their slot on the other side.
        intra = raw[..., 12].softmax(3)
        overlap = intra @ intra.transpose(2, 3)
        cross = raw[..., 10].repeat(1, 1, 1, 2) + raw[..., 11].repeat(1, 1, 1, 2).transpose(2, 3)
        extra = torch.where(same, q[..., 13:14] * overlap, cross)
        if self.kind == "blind":
            extra = extra * 0
        pair = q[..., None, :, 8] + q[..., 9:10] * same + extra
        pair = pair.masked_fill(self.diag, -1.0e4)
        # Adjust follower outcomes using the directed edge back to
        # the starter when they are on opposite sides.
        adjust = raw[..., 20:26].repeat(1, 1, 1, 2, 1).transpose(2, 3)
        if self.kind == "blind":
            adjust = adjust * 0
        role = q[..., None, :, 14:20] + adjust * (~same[..., None])
        return q, pair, role, same


def objective(out, y, _):
    q, pair, role, _same = out
    t = y[..., :4]
    labels = y[..., 4:]
    first = labels[..., 0]
    nxt = labels[..., 1]
    clock = q[..., :4]
    at = t.sum(2)
    denom = F.pad(clock, (0, 0, 0, 1)).logsumexp(2)
    race = (denom * (1 - at.cumsum(-1) + at)).sum(-1) - (t * clock).sum((2, 3))
    v = (pair * first[..., None]).sum(2) + (t * q[..., 4:8]).sum((2, 3))[..., None]
    second = F.pad(v, (0, 1)).logsumexp(-1) * first.sum(-1) - (v * nxt).sum(-1)
    tail = (role * first[..., None, None]).sum(2)
    kill = labels[..., 6]
    risk = torch.stack([nxt, nxt, kill, kill, kill - labels[..., 8], kill * labels[..., 4]], -1)
    branch = (F.softplus(tail) * risk - tail * labels[..., 5:11]).sum((2, 3))
    d = q[..., 27:]
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * labels).sum(2)).sum(-1)
    return (0.14 * raw + (0 if Relay.kind == "direct" else race + second + 0.45 * branch)).mean(1).sum()


def decode(out):
    q, pair, role, same = out
    law = F.pad(q[..., :4], (0, 0, 0, 1)).softmax(2)
    first = law[..., :10, :] * F.pad(law[..., 10:, :3].cumprod(-1), (1, 0), value=1.0)
    scores = pair[..., None] + q[..., 4:8].unsqueeze(3)
    p = F.pad(scores, (0, 0, 0, 1)).softmax(3)[..., :10, :] * first.unsqueeze(3)
    joint = p.sum(4)
    quiet = p[..., 2:].sum(4)
    hit, won, keep, safe, trade, riposte = role.sigmoid().unbind(-1)
    kill = joint * won
    race = torch.stack(
        [
            first.sum(-1),
            joint.sum(2),
            quiet.sum(2),
            (joint * same).sum(2),
            (joint * ~same).sum(2),
            (joint * hit).sum(2),
            kill.sum(2),
            (kill * keep).sum(2),
            (kill * safe).sum(2),
            (kill * (1 - safe) * trade).sum(2),
            (kill * ~same * riposte).sum(2),
            (quiet * same).sum(2),
        ],
        -1,
    )
    return torch.cat([race, F.pad(q[..., 27:], (0, 0, 0, 1)).softmax(2)[..., :10, :]], -1)


def metrics(b, q, k):
    p = q[..., 12:] if k == "direct" else q[..., :12]
    assert not (p * ~b["live"][..., None]).any()
    assert p.sum(1).max() < 1.0001
    if k != "direct":
        np.testing.assert_allclose(p[..., 3] + p[..., 4], p[..., 1], atol=1.0e-6)
        assert (p[..., 8] + p[..., 9] <= p[..., 6] + 1.0e-6).all()
        assert (p[..., 1].sum(1) <= p[..., 0].sum(1) + 1.0e-6).all()
    d = p - read(b)["y"]
    return {name: brier(d[..., j]) for j, name in enumerate(TASK)}


if __name__ == "__main__":
    out = Results("fire", MAIN[0], metrics)
    run(Relay, target, objective, decode, MAIN, TEST, design, out, short=True)
    out.finish()
