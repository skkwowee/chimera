"""Lazulite. Predict the friendly participant on a retained first kill.

Each side has its own five-player information set. Estimate whether the
first full second will pass with no shot, opposing HP damage or death,
then name the shooter or victim on that side when the first gun killer's
side earns a net player gain. A model with no action clock predicts the
same outcomes. Keep opponent identity and hidden state out of inputs.
Team telemetry and cue approximations follow Petalite. Development.
Primary strict first quiet retained role vs the direct head.
"""

import numpy as np
from apatiteear16 import design
from lazulitenet16 import OUT, F, run, torch
from petaliteear16 import Ear

MAIN = ("team", "wrong", "mute")
TEST = ("gun", "step", "old", "noeye", "alone", "quiet", "counts", "none", "direct", "fixed", "shift")


def path(s, k):
    return OUT / f"lazuliteear-{s}-{k}-local.npz"


class Listen(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor([-2.7, -3.2, -3.0, -3.0, -3.5, -4.4] * 2 + [-2.0], device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)
        n, b = q.shape[:2]
        event = q[..., :12].reshape(n, b, 2, 5, 2, 6).transpose(3, 4).reshape(n, b, 2, 10, 6)
        active = x[..., -1] > 0
        alarm = q[..., 12].reshape(n, b, 2, 5)
        return event, torch.logsumexp(alarm.masked_fill(~active, -1.0e4), -1)


def target(b):
    n = len(b["u"])
    y = b["y"].reshape(n, 2, 5, 5, -1)
    role = np.concatenate([y.sum(3), y.sum(2)[:, ::-1]], 2)
    return np.concatenate(
        [role[..., [0, 3, 4, 5]], np.broadcast_to((b["action"] < 64)[:, None, None, None], (*role.shape[:-1], 1))], -1
    )


def objective(q, y, _):
    p, alarm = q
    action = y[..., 0, 4]
    first, keep, late, quiet = y[..., :4].unbind(-1)

    def name(k, w):
        return (p[..., k] * w).sum(-1)

    z = F.pad(p, (0, 0, 0, 1)).logsumexp(3)
    raw = z[..., 3:].sum(-1) - name(3, first) - name(4, late) - name(5, quiet)
    early = keep - late
    next_ = late - quiet
    clock = F.softplus(alarm) - alarm * action
    event = action * (z[..., 0] + (1 - early.sum(-1)) * z[..., 1]) + (1 - action) * z[..., 2]
    seq = clock + event - name(0, early) - name(1, next_) - name(2, quiet)
    return (0.55 * raw + (0 if Listen.kind == "direct" else seq)).mean((1, 2)).sum()


def decode(q):
    p, alarm = q
    h = F.pad(p, (0, 0, 0, 1)).softmax(3)
    act = alarm.sigmoid()[..., None]
    early = act * h[..., :10, 0]
    late = act * h[..., 10:, 0] * h[..., :10, 1]
    quiet = (1 - act) * h[..., :10, 2]
    return torch.cat(
        [early + late + quiet, late + quiet, quiet, h[..., :10, 3], h[..., :10, 4], h[..., :10, 5], act], -1
    )


def output(b, s, k, q):
    assert q[..., :60].reshape(len(q), 2, 6, 10).sum(-1).max() <= 1.00001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Listen, target, objective, decode, MAIN, TEST, design, output, short=True)
