"""Apatite. Can two separate teams tell who is about to fight?

Each side uses Petalite friendly features and estimates for its own
players. No access to projected enemy rays, identities or coordinates.
Forecast a single eleven-way outcome per team. Name the friendly killer,
the friendly victim, or neither. Predict whether a trade follows and
also who returns the kill on the victim's side. Compare anonymous step
assignment with next living listener in training and inference. Quiet
reads remain eligible. Primary strict first role score. Development.
"""

import numpy as np
from apatitenet16 import BINS, OUT, F, run, torch
from petaliteear16 import Ear
from petaliteear16 import design as team

MAIN = ("team", "wrong", "mute")
TEST = ("gun", "step", "old", "noeye", "alone", "quiet", "counts", "none", "direct", "fixed", "shift")


def path(s, k):
    return OUT / f"apatiteear-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = team(z, b, "flat" if k == "shift" else k)
    if k == "fixed":
        x = x.clone()
        e = e.clone()
        x[..., 7:10] = 0
        e[..., 3] = 0
    return x, e


class Listen(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor([-4.3, -4.2, -3.1, -2.0, -3.1, -3.9] * 2 + [-4.5], device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)
        n, b = q.shape[:2]
        event = q[..., :12].reshape(n, b, 2, 5, 2, 6).transpose(3, 4).reshape(n, b, 2, 10, 6)
        return event, q[..., 12].reshape(n, b, 2, 5)


def target(b):
    n = len(b["u"])
    y = b["y"].reshape(n, 2, 5, 5, -1)
    obs = np.concatenate([y.sum(3), y.sum(2)[:, ::-1]], 2)
    lag = np.searchsorted(BINS, b["lag"])[:, None, None, None] == np.arange(3)
    response = (b["reply"][:, None] == np.arange(10)).reshape(n, 2, 5)
    return np.concatenate(
        [obs[..., 0:1] * lag, obs[..., [2, 0, 4]], np.pad(response, ((0, 0), (0, 0), (0, 5)))[..., None]], -1
    )


def objective(q, y, _):
    p, helper = q
    logit = p[..., :3]
    event = y[..., :3]
    a = event.sum(3)
    race = (F.pad(logit, (0, 0, 0, 1)).logsumexp(3) * (1 - a.cumsum(-1) + a)).sum(-1) - (logit * event).sum((3, 4))
    trade = (F.softplus(p[..., 3]) * y[..., 4] - p[..., 3] * y[..., 3]).sum(3)
    raw = (F.pad(p[..., 4:], (0, 0, 0, 1)).logsumexp(3) - (p[..., 4:] * y[..., 4:6]).sum(3)).sum(-1)
    support = F.pad(helper, (0, 1)).logsumexp(3) - (helper * y[..., :5, 6]).sum(3)
    return (0.5 * raw + 0.4 * support + (0 if Listen.kind == "direct" else race + trade)).mean((1, 2)).sum()


def decode(q):
    p, helper = q
    h = F.pad(p[..., :3], (0, 0, 0, 1)).softmax(3)
    times = h[..., :10, :] * F.pad(h[..., 10:, :2].cumprod(-1), (1, 0), value=1.0)
    kill = times.sum(-1)
    prob = p[..., 3].sigmoid()
    direct = F.pad(p[..., 4:], (0, 0, 0, 1)).softmax(3)[..., :10, :]
    support = F.pad(helper, (0, 1)).softmax(-1)[..., :5]
    return torch.cat([kill, kill * prob, times[..., 2] * (1 - prob), direct[..., 0], direct[..., 1], support], -1)


def output(b, s, k, q):
    assert q.shape[1:] == (2, 55)
    assert q[..., :10].sum(-1).max() <= 1.000001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Listen, target, objective, decode, MAIN, TEST, design, output, short=True)
