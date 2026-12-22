"""Lazulite. Predict the clear lead separately from the next kill.

Factor a retained kill with one full second before any action into
probability of a quiet second, probability of a first kill after that,
then side conversion for the exact pair. Use an auxiliary model of
early activity across all live pairs. Compare against the direct
retained pair forecast, including quiet late pairs on every clock.
Strict first quiet score is primary. Development spectator only.
"""

import numpy as np
from lazulitenet16 import OUT, F, Net, inputs, run, torch

MAIN = ("gate", "still", "direct")
TEST = ("alone", "inactive", "veil", "rotate", "silent", "basic")


def path(s, k):
    return OUT / f"lazulitegate-{s}-{k}-local.npz"


class Gate(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor([-3.0, -3.7, -4.0, 1.3, 1.3, -5.1, -4.4, -4.0, -4.6] + [0.0] * 30, device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)[..., :9]
        return q[..., 0].logsumexp(2), q[..., 1:]


def target(b):
    event = b["y"][..., 0]
    early = b["action"] < 64
    return np.concatenate(
        [
            np.broadcast_to(early[:, None, None], (*event.shape, 1)),
            (event & early[:, None])[..., None],
            (event & ~early[:, None])[..., None],
            b["y"][..., [3, 5, 4, 0]],
        ],
        -1,
    )


def objective(q, y, _):
    alarm, s = q
    a = y[..., 0, 0]
    clock = F.softplus(alarm) - a * alarm
    z = F.pad(s, (0, 0, 0, 1)).logsumexp(2)
    pair = (z[..., 0] * a + z[..., 1] * (1 - a)) - (s[..., :2] * y[..., 1:3]).sum((2, 3))
    keep = torch.stack([y[..., 3] - y[..., 4], y[..., 4]], -1)
    branch = (F.softplus(s[..., 2:4]) * y[..., 1:3] - s[..., 2:4] * keep).sum((2, 3))
    direct = y[..., [4, 5, 6, 3]]
    raw = (z[..., 4:] - (s[..., 4:] * direct).sum(2)).sum(-1)
    return (0.4 * raw + (0 if Gate.kind == "direct" else clock + pair + branch)).mean(1).sum()


def decode(q):
    alarm, s = q
    a = alarm.sigmoid()
    laws = F.pad(s, (0, 0, 0, 1)).softmax(2)[..., :50, :]
    p = laws[..., :2] * torch.stack([a, 1 - a], -1).unsqueeze(2)
    retained = p * s[..., 2:4].sigmoid()
    return torch.cat(
        [
            retained[..., 1:],
            retained.sum(-1, keepdim=True),
            p.sum(-1, keepdim=True),
            laws[..., 4:],
            a[..., None, None].expand_as(retained[..., 1:]),
        ],
        -1,
    )


def output(b, s, k, q):
    assert q[..., :7].sum(1).max() <= 1.00001
    assert not (q[..., :7] * ~b["possible"][..., None]).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Gate, target, objective, decode, MAIN, TEST, inputs, output, short=True)
