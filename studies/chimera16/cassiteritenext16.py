"""Cassiterite. Predict the next gun kill, then the one after that.

A first opposing kill chooses a time and a directed edge. The next
edge must exclude its victim. Give the first killer a new exposure and
repeat-kill score. Model rapid returns given that the first killer dies.
Predict the initial side's casualty gain conditional on no second, an
allied follow-up or an opposing answer. Marginalize all initial duels
and times, then all second duels. No held outcomes enter a forecast.
Direct heads share the same encoder. Primary strict first 51-class
second-pair Brier vs separately trained direct. Development only.
"""

import numpy as np
from cassiteriteflow16 import FILE
from cassiteritenet16 import design
from lazulitenet16 import OUT, F, Net, run, torch

MAIN = ("chain", "blank", "direct")
TEST = ("wrong", "solo", "still", "silent", "rotate", "veil", "inactive", "flat", "blind", "alone")


def path(s, k):
    return OUT / f"cassiteritenext-{s}-{k}-local.npz"


def event(b):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return dict(f)


def target(b):
    y = b["y"]
    next_ = event(b)["y"]
    ok = y[..., 0]
    ix = np.searchsorted((63, 191, 320), b["lag"])[:, None, None] == np.arange(3)
    second, trade, same, back, fall, repeat = np.moveaxis(next_, -1, 0)
    keep = y[..., 3]
    live = y[..., 1]
    heads = np.stack([ok, second, trade, same, back, fall, repeat, keep, live], -1)
    return np.concatenate([ok[..., None] & ix, heads], -1)


class Chain(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        # Time race, second clock, second edge, continuation, counter,
        # side, trade completion, retention, survival and direct logits.
        off = [-5.0, -4.0, -4.0] + [0.0, -0.65, -1.9] + [-4.0, 1.0, 1.5, 0.0, 0.7] + [3.8, 3.5, -1.6] + [1.8, 2.0, 3.0]
        off += [-4.0, -4.4, -6.0, -5.0, -5.0, -5.8, -6.0, -4.3, -4.3]
        self.offset = torch.tensor(off + [0.0] * (39 - len(off)), device="cuda")
        i = torch.arange(50, device="cuda")
        shooter = i // 5
        victim = i % 5 + (shooter < 5) * 5
        out = victim[:, None]
        legal = (out != shooter) & (out != victim)
        self.tags = torch.stack(
            [shooter[:, None] == shooter, shooter[:, None] == victim, shooter[:, None] // 5 == shooter // 5, ~legal], -1
        ).float()

    def forward(self, x, e):
        return super().forward(x, e)[..., :26], self.tags


def branch(a, q, tags):
    # a has a row per possible first kill (one for the training loss).
    repeat, fall, same, illegal = tags.unbind(-1)
    d = q[..., None, :, 6]
    if Chain.kind != "blind":
        d = d + a[..., 7:8] * repeat + a[..., 8:9] * fall + a[..., 9:10] * same
    return d - 1e4 * illegal


def objective(out, y, _):
    q, tags = out
    choice = y[..., :3]
    truth = y[..., 3:]
    first, second, trade, same, back, fall, _, keep, live = truth.unbind(-1)
    t = q[..., :3]
    at = choice.sum(2)
    rate = F.pad(t, (0, 0, 0, 1)).logsumexp(2)
    wait = (rate * (1 - at.cumsum(-1) + at)).sum(-1)
    clock = wait - (t * choice).sum((2, 3))
    # Fit conditional transitions only on actual training kills.
    fired = first.sum(-1)
    a = (q * first[..., None]).sum(2)
    rel = first @ tags.flatten(1)
    logits = branch(a.unsqueeze(2), q, rel.reshape(*a.shape[:2], 1, 50, 4)).squeeze(2)
    when = at if Chain.kind != "flat" else fired[..., None] / 3
    logits = logits + (a[..., 3:6] * when).sum(-1, keepdim=True)
    more = F.pad(logits, (0, 1)).logsumexp(-1) * fired - (second * logits).sum(-1)
    reply = q[..., 10]
    rev = (F.softplus(reply) * fall - reply * trade).sum(-1)
    ref = torch.stack([fired - second.sum(-1), same.sum(-1), back.sum(-1)], -1)
    h = a[..., 11:14]
    margin = (F.softplus(h) * ref - h * ref * keep.sum(-1, keepdim=True)).sum(-1)
    h = q[..., 14:17]
    life = (F.softplus(h) * choice - h * choice * live[..., None]).sum((2, 3))
    p = q[..., 17:]
    raw = (F.pad(p, (0, 0, 0, 1)).logsumexp(2) - (p * truth).sum(2)).sum(-1)
    loss = 0.2 * raw + (0 if Chain.kind == "direct" else clock + more + rev + margin + 0.45 * life)
    return loss.mean(1).sum()


def decode(out):
    q, tags = out
    h = F.pad(q[..., :3], (0, 0, 0, 1)).softmax(2)
    p = h[..., :50, :] * F.pad(h[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)
    timing = q[..., 3:6]
    if Chain.kind == "flat":
        timing = timing.mean(-1, keepdim=True)
    scores = branch(q, q, tags)
    conditional = F.pad(scores[..., None] + timing.unsqueeze(-2), (0, 0, 0, 1)).softmax(3)
    joint = (p.unsqueeze(3) * conditional[..., :50, :]).sum(-1)
    first = p.sum(-1)
    second = joint.sum(2)
    repeat, fall, same, _ = tags.unbind(-1)
    killed = (joint * fall).sum(2)
    traded = killed * q[..., 10].sigmoid()
    together = joint * same
    other = joint * (1 - same)
    weights = torch.stack([(first - joint.sum(3)).clamp_min(0), together.sum(3), other.sum(3)], -1)
    kept = (weights * q[..., 11:14].sigmoid()).sum(-1)
    life = (p * q[..., 14:17].sigmoid()).sum(-1)
    answers = torch.stack(
        [first, second, traded, together.sum(2), other.sum(2), killed, (joint * repeat).sum(2), kept, life], -1
    )
    raw = F.pad(q[..., 17:], (0, 0, 0, 1)).softmax(2)[..., :50, :]
    return torch.cat([answers, raw], -1)


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
    assert (q[..., 1].sum(1) <= q[..., 0].sum(1) + 1e-5).all()
    assert (q[..., 2] <= q[..., 5] + 1.0e-6).all()
    assert (q[..., 5] <= q[..., 4] + 1.0e-6).all()
    np.testing.assert_allclose(q[..., 3] + q[..., 4], q[..., 1], atol=1.0e-6)
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Chain, target, objective, decode, MAIN, TEST, design, output, short=True)
