"""Perovskite. Who takes the first kill, and how did it start?

Compare the Diaspore two-kill model under a common input design.
Choose a killer and victim first, then predict whether that killer
started a rapid exchange, someone else or no unique shooter started
it, or the first second was quiet. The continuation, killer survival
and gain models integrate over this branch. Compare ordering by time
with identical parameterization, the old competing hazards, and
direct casualty heads. Primary strict first sustained margin vs time.
Development only. Avoid writing large edge predictions to disk.
"""

import numpy as np
from chrysoberylpool16 import OUT, F, Link, run, torch
from chrysoberylpool16 import decode as integrate
from chrysoberylpool16 import objective as loss
from chrysoberylpool16 import target as labels
from diasporehit16 import design
from perovskitebank16 import read

MAIN = ("starter", "time", "race", "direct")
TEST = ("nohistory", "still", "silent", "veil", "peer", "empty", "alone")


def path(s, k):
    return OUT / f"perovskitepool-{s}-{k}-local.npz"


def target(b):
    t = labels(b)
    started = read(b)["starter"].repeat(5, 1)
    quiet = (b["action"] >= 64)[:, None]
    turn = np.where(quiet, 2, np.where(started, 0, 1))
    y = t[..., 3:4].astype(bool) & (turn[..., None] == np.arange(3))
    np.testing.assert_array_equal(y.sum(2).sum(1), t[..., 3].sum(1))
    return np.concatenate([t, y], -1)


def compete(identity, gate):
    # Identity is a score against no first kill. Each row of gate
    # partitions just that pair's mass. Express this joint law as three
    # hazards so the original likelihood and integrator can be reused.
    joint = identity.unsqueeze(-1) + gate.log_softmax(-1)
    groups = joint.logsumexp(2)
    tail = F.pad(groups[..., 1:], (0, 1)).flip(-1).logcumsumexp(-1).flip(-1)
    return joint - tail.unsqueeze(2)


class Switch(Link):
    def __init__(self, n, da, de):
        Link.kind = Switch.kind
        super().__init__(n, da, de)
        if self.kind not in ("race", "direct"):
            self.offset[:3] = 0.0
            self.offset[38] = -4.0

    def forward(self, x, e):
        q, tags, team = super().forward(x, e)
        if self.kind not in ("race", "direct"):
            a = compete(q[..., 38], q[..., :3])
            q = torch.cat([a, q[..., 3:]], -1)
        return q, tags, team


def objective(out, y, k):
    if Switch.kind not in ("time", "race", "direct"):
        y = torch.cat([y[..., 17:], y[..., 3:17]], -1)
    return loss(out, y[..., :17], k)


def decode(out):
    q, _, _ = out
    if Switch.kind not in ("race", "direct"):
        law = F.pad(q[..., :3], (0, 0, 0, 1)).softmax(2)
        joint = law[..., :50, :] * F.pad(law[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)
        direct = F.pad(q[..., 38], (0, 1)).softmax(2)[..., :50]
        torch.testing.assert_close(joint.sum(-1), direct, atol=2.0e-6, rtol=2.0e-5)
    return integrate(out)


def output(b, s, k, q):
    assert q[..., :14].reshape(len(q), 7, 2).sum(-1).max() <= 1.00001
    assert (q[:, 4:6] <= q[:, :2] + 1.0e-5).all()
    assert (q[:, 10:12] + q[:, 12:14][:, ::-1] <= q[:, 8:10] + 1.0e-5).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Switch, target, objective, decode, MAIN, TEST, design, output, short=True)
