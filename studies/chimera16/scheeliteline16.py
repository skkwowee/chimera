"""Scheelite. Does the line between the two racers matter?

Give every scoring candidate the prefix V-A geometry. Compare with the
next live ally's line on their own rival, or zeros. Outcomes always use
the original nearest rival. Enforce role eligibility on the three direct
secondary tasks in all Line fits. Primary strict first scorer Brier vs
blank. Development only.
"""

import numpy as np
from gapfresh16 import rotate
from scheelitenet16 import OUT, Net, decode, objective, run, target, tensor, torch
from scheelitenet16 import design as base

MAIN = ("line", "blind", "cycle")
TEST = ("still", "inactive", "veil", "rotate", "silent", "direct", "alone")


def path(s, k):
    return OUT / f"scheeliteline-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = base(z, b, k)
    n = len(x)
    rival = tensor(b["rival"] % 5)
    row = torch.arange(n, device="cuda")[:, None]
    slot = torch.arange(10, device="cuda")
    line = e[row, slot, rival, :38]
    if k == "cycle":
        line = line[row, tensor(rotate(b["live"]))]
    if k == "blind":
        line = line * 0
    return torch.cat([x, line], -1), e


class Line(Net):
    def forward(self, x, e):
        q = super().forward(x, e)
        i = torch.arange(10, device=q.device)
        allow = (i >= 5) & ((i[:, None] % 5) != (i % 5))
        active = torch.stack([allow, allow, (i < 5).expand_as(allow)], -1)
        return torch.cat([q[..., :9], q[..., 9:].masked_fill(~active, -1.0e4)], -1)


def output(b, s, k, q):
    assert q[..., 16:26].sum(-1).max() <= 1.00001
    assert not (q * (~b["live"])[..., None]).any()
    assert not (q[..., 13] * ~b["eligible"]).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":

    def loss(q, y, k):
        Net.kind = Line.kind
        return objective(q, y, k)

    run(Line, target, loss, decode, MAIN, TEST, design, output, short=True)
