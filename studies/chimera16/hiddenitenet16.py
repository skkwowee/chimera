"""Hiddenite. Who survives hurt when the opposing guns fall?

Each live player faces a mixture over the five opposing slots. Weight
each by estimated chance of an incoming gun hit, normalizing over live
opponents. Predict injury conditional on survival, then fraction of HP
lost given injury. Fit two endpoints for each quantity according to
whether the selected opposing player is alive or dead at two seconds.
For the likelihood, mix with the actual casualty set in training only.
For inference, integrate over all 1024 predicted sets, saving moments
in three exchange outcomes by net losses. One set can contain several
deaths. No actual future value is an input at prediction.

The marginal control has identical exposures, seeds and auxiliary
targets but uses the same parameters regardless of the opponent's
fate. Primary is joint Brier on further injury with survival by exchange
outcome across all living players at the impact. Development only.
"""

import numpy as np
from euclasenet16 import Ready
from monaziteear16 import REV, K, V, indices, tensor
from prehnitenet16 import OUT, WIDTH, Race, compact, future, races, run, state, torch
from prehnitenet16 import design as original
from torch.nn import functional as F
from viburnumnet16 import SETS

MAIN = ("linked", "marginal")
TEST = ("uniform", "rotate", "lagged", "still", "quiet", "long")
SIZE = WIDTH + 8
COUNT = SETS[:, 5:].sum(1) - SETS[:, :5].sum(1)
BAND = np.eye(3)[np.sign(COUNT).astype(int) + 1]
# First ten indicators measure survival, next fifty joint survival
# of a player with an opposing loss. Mask the inactive slots later.
MOMENT = np.c_[1 - SETS, (1 - SETS[:, V]) * SETS[:, K]]
BASIS = (BAND[:, :, None] * MOMENT[:, None]).reshape(1024, -1)


def path(s, k):
    return OUT / f"hiddenitenet-{s}-{k}-local.npz"


def design(t, u, state, k):
    args, prior, steps = original(t, u, state, k)
    key = {"lagged": "past", "still": "stationary"}.get(k, "race")
    extra = races(t, u, state, key)
    mapping = indices(t["live"])
    return args, np.c_[prior, extra.reshape(len(extra), -1), mapping.astype("f")], steps


class Injury(Race):
    def __init__(self, *args):
        super().__init__(*args)
        self.factor = torch.nn.Parameter(torch.zeros(args[0], SIZE, 4, device=self.bit.device))
        self.moments = tensor(BASIS)
        self.reverse = tensor(REV)

    def forward(self, x, e, z, live, op, offset):
        n, m = live.shape[:2]
        old = offset[..., : -(50 * WIDTH + 10)]
        source, event, amount, dead = super().forward(x, e, z, live, op, old)
        (energy, end, turn, damage, reply, _, _), _ = source
        risk = (damage.softmax(-1)[..., :2] * op[..., None]).detach()
        incoming = risk.sum(-1)
        w = incoming + 0.002 * op
        if self.key == "uniform":
            w = op.float()
        if self.key == "rotate":
            ix = offset[..., -10:].long().index_select(-1, self.dk) % 5
            w = w.reshape(n, m, 10, 5).gather(3, ix.reshape(n, m, 10, 5)).flatten(-2) * op
        w = w.reshape(n, m, 10, 5)
        w = w / w.sum(-1, keepdim=True).clamp_min(1.0e-6)
        faced = offset[..., -(50 * WIDTH + 10) : -10].reshape(n, m, 50, WIDTH)
        rival = dead.index_select(-1, self.dk).detach()
        pair = torch.stack(
            [
                torch.ones_like(incoming),
                incoming,
                risk[..., 0],
                incoming.index_select(2, self.reverse),
                rival,
                turn.softmax(-1)[..., 0].index_select(-1, self.dk).detach(),
                reply.softmax(-1)[..., :2].sum(-1).detach(),
                incoming * rival,
            ],
            -1,
        )
        f = torch.cat([faced, pair], -1).reshape(n, m, 10, 5, SIZE)
        mix = (f * w[..., None]).sum(3)
        coef = (2 * mix.flatten(1, 2) @ self.factor).reshape(n, m, 10, 4)
        common = torch.stack([event, amount], -1) + coef[..., :2]
        shift = coef[..., 2:]
        if self.key == "marginal":
            shift = shift * 0
        ends = torch.stack([common - shift, common + shift], -2).sigmoid()
        prob = ends[..., 0]
        return source, prob, prob * ends[..., 1], w

    def loss(self, output, y, actor, hit, live, op):
        source, prob, cost, w = output
        main = Ready.loss(self, source, y, actor[..., :3], hit, live, op)
        actual = self.bit[y[..., 0]].index_select(-1, self.dk).reshape_as(w)
        p = (actual * w).sum(-1).clamp(0, 1)
        event = prob[..., 0].lerp(prob[..., 1], p)
        amount = cost[..., 0].lerp(cost[..., 1], p) / event.clamp_min(1.0e-7)
        start, final = actor[..., 3:].unbind(-1)
        hurt = (final > 0) & (final < start)

        def loss(x, y):
            return F.binary_cross_entropy(x.clamp(1.0e-6, 1 - 1.0e-6), y, reduction="none")

        penalty = loss(event, hurt.float()) * (final > 0) + loss(amount, 1 - final / start.clamp_min(1)) * hurt
        return main + 0.45 * penalty.sum(2).mean(1).sum()

    def predict(self, output, offset, live, op):
        source, prob, cost, w = output
        full = Ready.predict(self, source, offset, live, op)
        n, m = live.shape[:2]
        q = (full[..., :1024].double() @ self.moments).float().view(n, m, 3, 60)
        alive = q[..., :10] * live[:, :, None, :]
        fallen = (q[..., 10:].reshape(n, m, 3, 10, 5) * w[:, :, None]).sum(-1)
        fallen = torch.minimum(alive, fallen)

        def total(end):
            return (alive - fallen) * end[:, :, None, :, 0] + fallen * end[:, :, None, :, 1]

        return torch.cat([full, alive.flatten(2), total(prob).flatten(2), total(cost).flatten(2)], -1)


def save(t, v, p):
    alive, wound, cost = p[:, 1675:].reshape(len(p), 3, 3, 10).transpose(1, 0, 2, 3)
    q = compact(t, v, np.c_[p[:, :1675], wound.sum(1), cost.sum(1)])
    np.testing.assert_allclose(alive.sum(1) + q["death"], t["live"], atol=2.0e-6)
    assert np.all((cost >= 0) & (cost <= wound + 1e-7) & (wound <= alive + 1e-7))
    return dict(q, alive_band=alive, wound_band=wound, cost_band=cost)


if __name__ == "__main__":
    run(path, lambda s: MAIN + (TEST if s == "strict" else ()), state, design, Injury, save, future, 1765)
