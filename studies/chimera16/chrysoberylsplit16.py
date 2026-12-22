"""Chrysoberyl. Separate second-pair identity from encounter probability.

Use the same 50 ordered edges, input blocks and training schedule as
Cassiterite. Compare learning an explicit second-kill rate with using
one categorical head for 50 pairs plus null. Two hazards model a first
and then a second kill. A single hazard ignores the intermediate event.
A time model instead conditions on one of three first-kill intervals.
All versions have the same direct and conditional auxiliary outputs,
except direct-only, which learns only the direct distribution.
Primary strict first second-pair Brier for two hazards vs one. Development.
"""

import numpy as np
from cassiteritenext16 import OUT, F, Net, design, run, target, torch

MAIN = ("two", "one", "time", "direct")
TEST = ("solo", "blank", "wrong", "still", "silent", "rotate", "veil", "inactive", "alone", "naming")


def path(s, k):
    return OUT / f"chrysoberylsplit-{s}-{k}-local.npz"


class Split(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        off = [-2.9, -3.0, -3.9, -4.5, -3.7, -3.6, -3.9, -3.6, -4.4, -5.0, -4.0, -4.5]
        self.offset = torch.tensor(off + [0.0] * (39 - len(off)), device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)[..., :12]
        return q[..., :9].logsumexp(2), q[..., 9:]


def objective(out, y, _):
    z, p = out
    event = y[..., :3].sum(2)
    a = event.sum(-1)
    first = y[..., 3]
    second = y[..., 4]
    two = second.sum(-1)
    f, s, d = p.unbind(-1)
    choose = f.logsumexp(-1) * a - (f * first).sum(-1)
    name = s.logsumexp(-1) * two - (s * second).sum(-1)
    direct = F.pad(d, (0, 1)).logsumexp(-1) - (d * second).sum(-1)

    def binary(q, t, r):
        return F.softplus(q) * r - q * t

    clock = binary(z[..., 0], a, 1)
    if Split.kind == "one":
        branch = clock + binary(z[..., 1], two, 1)
    elif Split.kind == "time":
        branch = (
            binary(z[..., 3:6], event, 1 - event.cumsum(-1) + event)
            + binary(z[..., 6:9], event * two[..., None], event)
        ).sum(-1)
    else:
        branch = clock + binary(z[..., 2], two, a)
    loss = 0.45 * direct + (0 if Split.kind == "direct" else choose + name + branch)
    if Split.kind == "naming":
        loss = direct + choose + clock
    return loss.mean(1).sum()


def decode(out):
    z, p = out
    f, s, d = p.unbind(-1)
    first = z[..., 0:1].sigmoid()
    two = first * z[..., 2:3].sigmoid()
    if Split.kind == "one":
        two = z[..., 1:2].sigmoid()
    if Split.kind == "time":
        h = z[..., 3:6].sigmoid()
        inc = h * F.pad((1 - h[..., :2]).cumprod(-1), (1, 0), value=1.0)
        first = inc.sum(-1, keepdim=True)
        two = (inc * z[..., 6:9].sigmoid()).sum(-1, keepdim=True)
    return torch.stack([s.softmax(-1) * two, F.pad(d, (0, 1)).softmax(-1)[..., :50], first * f.softmax(-1)], -1).clamp(
        0, 1
    )


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Split, target, objective, decode, MAIN, TEST, design, output, short=True)
