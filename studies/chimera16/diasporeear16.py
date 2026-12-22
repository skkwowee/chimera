"""Diaspore. Can the team name a fatal first hit from friendly data?

Use each side's friendly equipment, recent personal shots and shared
prefix estimates of screen exposure and anonymous sound reports. The
two teams never see the other side's inventory or coordinates. A first
gun HP event identifies one friendly role, shooter or victim. Given
this role predict whether the same hit kills its target immediately.
Compare directly predicting that person and role. Primary strict first
lethal role Brier, kit vs no added equipment. Development only.
"""

import numpy as np
from cassiteriteear16 import OUT, Ear, F, roles, run, torch
from chrysoberylear16 import design as reports
from diasporefire16 import history
from diasporehit16 import target as outcomes
from diasporepool16 import equipment, tensor

MAIN = ("kit", "empty")
TEST = ("direct", "stale", "nofamily", "noclock", "none", "noeye", "wrong", "swap", "nohistory")


def path(s, k):
    return OUT / f"diasporeear-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = reports(z, b, k)
    gun = history(z, b, 0)[0] * b["live"][..., None]
    if k == "nohistory":
        gun = gun * 0
    extra = equipment(z, b, "peer" if k == "swap" else k)
    return torch.cat([x[..., :-1], tensor(extra), tensor(gun.reshape(len(x), 2, 5, -1)), x[..., -1:]], -1), e


def target(b):
    y = outcomes(b)
    return np.stack([roles(y[..., i]) for i in (1, 2, 3, 10, 6)], -1)


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(
            [-2.6, -1.0, -0.45, -3.8, -4.0, -3.0] + [-2.6, -1.0, -0.45, -3.8, -4.0, -3.0] + [0.0], device="cuda"
        )

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e)
        return q[..., :12].reshape(n, b, 2, 5, 2, 6).transpose(3, 4).reshape(n, b, 2, 10, 6)


def objective(p, y, _):
    hit, now, late, _, kill = y.unbind(-1)
    z = F.pad(p, (0, 0, 0, 1)).logsumexp(3)
    select = z[..., 0] - (p[..., 0] * hit).sum(-1)
    branch = (
        F.softplus(p[..., 1]) * hit - p[..., 1] * now + F.softplus(p[..., 2]) * (hit - now) - p[..., 2] * late
    ).sum(-1)
    truth = torch.stack([now, late, kill], -1)
    raw = (z[..., 3:] - (p[..., 3:] * truth).sum(3)).sum(-1)
    return (0.45 * raw + (0 if Team.kind == "direct" else select + branch)).mean((1, 2)).sum()


def decode(p):
    q = F.pad(p, (0, 0, 0, 1)).softmax(3)[..., :10, :]
    hit = q[..., 0]
    now = hit * p[..., 1].sigmoid()
    late = (hit - now) * p[..., 2].sigmoid()
    return torch.cat([hit, now, late, q[..., 3], q[..., 4], q[..., 5]], -1)


def output(b, s, k, q):
    a = q.reshape(len(q), 2, 6, 10)
    assert a.sum(-1).max() <= 1.00001
    assert not (a.reshape(len(q), 2, 6, 2, 5) * ~b["live"].reshape(len(q), 2, 1, 1, 5)).any()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Team, target, objective, decode, MAIN, TEST, design, output, short=True)
