"""Chrysoberyl. Which two players fight second after a quiet second?

First forecast the quiet second. For immediate action and continued
silence separately, predict a first gun kill and the next edge given
the first, excluding the first victim from either role. Add scores
for the same shooter, the first shooter falling, allied follow-ups and
a learned affinity between the two fights. Auxiliary outcomes include
first shooter survival, trades and five-second advantage. Marginalize
before scoring. Compare with direct training, removing affinity, and
allowing the first victim to reappear. Strict first quiet second-pair
Brier vs direct is primary. All development preplant pauses.
"""

import numpy as np
from cassiteritenext16 import OUT, Chain, F, Net, design, event, run, torch

MAIN = ("track", "direct", "legal")
TEST = ("unmask", "basic", "blank", "wrong", "still", "silent", "rotate", "inactive", "veil", "alone")


def path(s, k):
    return OUT / f"chrysoberyltrack-{s}-{k}-local.npz"


def target(b):
    early = b["action"] < 64
    edge = event(b)["y"]
    first = b["y"][..., 0]
    keep = b["y"][..., 3]
    surv = b["y"][..., 1]
    return np.stack(
        [
            np.broadcast_to(early[:, None], first.shape),
            first,
            edge[..., 0],
            edge[..., 1],
            edge[..., 4],
            keep,
            surv,
            edge[..., 3],
        ],
        -1,
    )


class Track(Chain):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        off = [-3.0, -3.5, -4.2, -3.9, -4.6, 1.0, 1.3, 0.0, 0.0, -0.15, 0.65, 1.0, 1.3, 1.5]
        off += [-3.9, -4.5, -5.8, -6.1, -5.0, -4.4] + [0.0] * 16 + [1.65, 2.1, 0.0]
        self.offset = torch.tensor(off, device="cuda")

    def forward(self, x, e):
        q = Net.forward(self, x, e)
        return q[..., 0].logsumexp(2), q, self.tags


def transition(a, q, tags):
    repeat, fall, same, illegal = tags.unbind(-1)
    z = a[..., 8:10].unsqueeze(-2) + q[..., 3:5].unsqueeze(-3)
    extra = repeat * a[..., 5:6] + fall * a[..., 6:7] + same * a[..., 7:8]
    if Track.kind == "basic":
        extra = extra * 0
    if Track.kind not in ("legal", "basic"):
        link = torch.tanh(a[..., 20:28]) @ torch.tanh(q[..., 28:36]).transpose(-1, -2)
        extra = extra + 0.5 * link
    if Track.kind != "unmask":
        extra = extra - 1e4 * illegal
    return z + extra.unsqueeze(-1)


def objective(out, y, _):
    alarm, q, tags = out
    first, second, trade, fall, keep, surv, _ = y[..., 1:].unbind(-1)
    early = y[..., 0, 0]
    phase = torch.stack([early, 1 - early], -1)
    clock = F.softplus(alarm) - alarm * early

    def choose(score, truth):
        return F.pad(score, (0, 0, 0, 1)).logsumexp(2) - (score * truth[..., None]).sum(2)

    initial = choose(q[..., 1:3], first)
    a = (q * first[..., None]).sum(2, keepdim=True)
    rel = (first @ tags.flatten(1)).reshape(*q.shape[:2], 1, 50, 4)
    logits = transition(a, q, rel).squeeze(2)
    response = choose(logits, second) * first.sum(-1, keepdim=True)

    def binary(score, label, at):
        return (F.softplus(score) * at[..., None] - score * label[..., None]).sum(2)

    extra = binary(q[..., 10:12], trade, fall) + binary(q[..., 12:14], keep, first) + binary(q[..., 36:38], surv, first)
    seq = clock + ((initial + response + 0.5 * extra) * phase).sum(-1)
    labels = torch.stack([first, second, second * phase[..., 1:], trade, first * phase[..., 1:], keep], -1)
    d = q[..., 14:20]
    direct = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * labels).sum(2)).sum(-1)
    return (0.29 * direct + (0 if Track.kind == "direct" else seq)).mean(1).sum()


def decode(out):
    alarm, q, tags = out
    early = alarm.sigmoid()
    phase = torch.stack([early, 1 - early], -1)
    p = F.pad(q[..., 1:3], (0, 0, 0, 1)).softmax(2)[..., :50, :] * phase.unsqueeze(-2)
    scores = transition(q, q, tags)
    cond = F.pad(scores, (0, 0, 0, 1)).softmax(3)[..., :50, :]
    joint = p.unsqueeze(3) * cond
    second = joint.sum(2)
    repeat, fall, same, _ = tags.unbind(-1)
    traded = (joint * fall[..., None]).sum(2) * q[..., 10:12].sigmoid()
    kept = p * q[..., 12:14].sigmoid()
    live = p * q[..., 36:38].sigmoid()
    answer = (joint * (1 - same[..., None])).sum(2)
    both = torch.stack(
        [
            p.sum(-1),
            second.sum(-1),
            second[..., 1],
            traded.sum(-1),
            p[..., 1],
            kept.sum(-1),
            live.sum(-1),
            answer.sum(-1),
            answer[..., 1],
            traded[..., 1],
        ],
        -1,
    )
    raw = F.pad(q[..., 14:20], (0, 0, 0, 1)).softmax(2)[..., :50, :]
    return torch.cat([both, raw], -1)


def output(b, s, k, q):
    assert q.sum(1).max() <= 1.00001
    assert not (q * ~b["possible"][..., None]).any()
    assert (q[..., 1].sum(1) <= q[..., 0].sum(1) + 1.0e-5).all()
    assert (q[..., 2] <= q[..., 1] + 1.0e-6).all()
    assert (q[..., 9] <= q[..., 8] + 1.0e-6).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Track, target, objective, decode, MAIN, TEST, design, output, short=True)
