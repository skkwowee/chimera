"""Andradite. Can an opponent kill on the victim's first incoming gun hit?

For each ordered pair predict an opposing firearm kill on the first
tick the target takes opposing gun damage after the pause. Credit the
recorded killer only if they also deal gun damage at that tick. Ties
can include multiple bullets or attackers. Several victims can fall.
Keep deaths on the original pause outside the target.

Train multiple routes on detached outputs of the empirical timing
model. Kill conditions on a specific gun kill and its interval. Hit
conditions on damage by this opponent and its first interval. Direct
uses the same features with no conditioning on later events in fitting.
Return predicts a lethal opening followed by a surviving teammate
revenge, conditioning on a forecast return. No observed future events
are predictors. Primary is summed first-fatal Brier by attacker, victim
and time (1–48 or 49–128 ticks), Kill versus Hit on all development
impact clocks. No outcome selection. Spectator only.
"""

import numpy as np
from andraditenet16 import OUT, WIDTH, Lethal, Prior, design, future, run, setup, torch
from andraditenet16 import path as original
from monaziteear16 import REV, SPLIT, START, K, V
from torch.nn import functional as F

TEST = ("learned", "no_tail")
EXTRA = 10


def path(s, k):
    return OUT / f"andraditefirst-{s}-{k}-local.npz"


def labels(t):
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        dt = f["duel"][:, REV]
        kill = f["killer"][:, V] == K % 5
    first = dt.reshape(len(dt), 10, 5).min(2)
    fatal = kill & (dt == t["dt"][:, V]) & (first[:, V] == dt)
    early = fatal & (dt <= 48)
    assert np.all(fatal <= (dt <= 128))
    return dt, kill, fatal, np.stack([early, fatal & ~early], 2)


def targets(t):
    fatal = labels(t)[2]
    first = fatal.reshape(len(fatal), 10, 5).sum(2)
    assert first.max() == 1
    print("first fatal", first.sum(), flush=True)
    return np.concatenate([future(t), first[..., None]], 2)


def components(base, live, op, model):
    (out, cond), _, _, dead = base
    n, m = live.shape[:2]
    energy, end, turn, damage, reply, _, _ = out
    cause = dead[..., None] * end.softmax(-1)
    early = cause[..., :5]
    mid = early * cond[..., 3].exp()
    kills = torch.stack([early - mid, mid + cause[..., 6:11]], -1).reshape(n, m, 50, 2)
    hits = damage.softmax(-1)[..., :2] * op[..., None]
    both = (energy.softmax(-1) @ model.stats.T)[..., 10:35]
    both = torch.cat([both, both.reshape(n, m, 5, 5).transpose(-1, -2).flatten(-2)], -1)
    returns = both * reply.softmax(-1)[..., :2].sum(-1)
    return kills, hits, returns, turn.softmax(-1)


class Opening(Lethal):
    def __init__(self, *args):
        super().__init__(*args)
        self.conv = torch.nn.Parameter(torch.zeros(args[0], WIDTH + 16, 7, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        base = super().forward(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        with torch.no_grad():
            kills, hits, returns, turn = components(base, live, op, self)
            a, b = offset[..., -100:].reshape(n, m, 50, 2).unbind(-1)
            log = torch.logit(a.clamp(0.03, 0.97))
            if self.key == "no_tail":
                a, b, log = a * 0, b * 0, log * 0
            f = offset[..., -(WIDTH * 50 + 100) : -100].reshape(n, m, 50, WIDTH)
            other = hits.reshape(n, m, 10, 5, 2).sum((3, 4)).index_select(2, self.dv) - hits.sum(-1)
            cov = torch.stack(
                [
                    torch.ones_like(a),
                    a,
                    b,
                    log * 0.25,
                    *kills.unbind(-1),
                    *hits.unbind(-1),
                    returns,
                    other,
                    turn[..., 0].index_select(-1, self.dk),
                    turn[..., 0].index_select(-1, self.dv),
                    *torch.logit(hits.clamp(0.001, 0.999)).mul(0.2).unbind(-1),
                    *torch.logit(kills.clamp(0.001, 0.999)).mul(0.2).unbind(-1),
                ],
                -1,
            )
            data = torch.cat([f, cov], -1).flatten(1, 2)
        adjust = (2 * data @ self.conv).reshape(n, m, 50, 7)
        prior = log if self.key != "learned" else 0 * log
        k = adjust[..., :2] + prior[..., None] + 1.0
        h = adjust[..., 2:4] + prior[..., None]
        d = adjust[..., 4:6] + torch.logit(hits.clamp(0.00001, 0.99999)) - 1.0
        r = adjust[..., 6] + prior + 1.0
        return base, (kills, hits, returns), (k, h, d, r)

    def loss(self, output, y, actor, hit, live, op):
        base, _, (k, h, d, r) = output
        main = super().loss(base, y, actor[..., :5], hit, live, op)
        who = actor[..., 0].index_select(2, self.dv)
        kill = (who % 6 == self.dk % 5) & (who < 12)
        first = actor[..., 5].index_select(2, self.dv).bool() & kill
        early = hit[..., 0] == 0
        hitbin = torch.stack([early, hit[..., 0] == 1], -1)
        before = (who < 5) & (actor[..., 2].index_select(2, self.dv) < 3)
        killbin = torch.stack([kill & before, kill & ~before], -1)
        truth = first[..., None] & hitbin

        def ce(p, y):
            return F.binary_cross_entropy_with_logits(p, y.float(), reduction="none")

        extra = (ce(k, truth) * killbin + ce(h, truth) * hitbin + ce(d, truth) * op[..., None]).sum(-1)
        extra += ce(r, first) * (hit[..., 1] < 2)
        return main + extra.sum(2).mean(1).sum()

    def predict(self, output, offset, live, op):
        base, (kills, hits, returns), (k, h, d, r) = output
        p = super().predict(base, offset, live, op)
        q = kills * k.sigmoid()
        cond = q.sum(-1) / kills.sum(-1).clamp_min(1.0e-8)
        # All products evaluated within seed before averaging.
        vals = torch.cat(
            [
                q,
                hits * h.sigmoid(),
                d.sigmoid() * op[..., None],
                (returns * r.sigmoid())[..., None],
                (returns * cond)[..., None],
                hits.sum(-1, keepdim=True),
                kills.sum(-1, keepdim=True),
            ],
            -1,
        )
        return torch.cat([p, vals.flatten(2)], -1)


def save(t, v, p):
    q = p[:, 1695:].reshape(len(p), 50, EXTRA)
    assert (q >= 0).all() and (q <= 1.0001).all()
    assert np.all(q[..., :2].sum(-1) <= q[..., 9] + 1.0e-6)
    assert np.all(q[..., 2:4].sum(-1) <= q[..., 8] + 1.0e-6)
    return dict(
        e=t["e"],
        r=t["r"],
        kill=q[..., :2],
        hit=q[..., 2:4],
        direct=q[..., 4:6],
        trade=q[..., 6],
        simple=q[..., 7],
        damage=q[..., 8],
        gun=q[..., 9],
        wound=p[:, 1675:1685],
    )


if __name__ == "__main__":
    run(
        path,
        lambda s: ("joint",) + (TEST if s == "strict" else ()),
        setup,
        design,
        Opening,
        save,
        targets,
        1695 + 50 * EXTRA,
        Prior,
    )
    for s in SPLIT:
        with np.load(path(s, "joint")) as a, np.load(original(s, "curve")) as b:
            np.testing.assert_allclose(a["wound"], b["wound"], atol=2.0e-7, rtol=0)
