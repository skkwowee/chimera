"""Spodumene. Can an ally eliminate a threat before the next hit?

For every live ordered cross-team pair V, K at an impact, consider
an opposing gun kill of K by a teammate of V other than V. It must
precede V's next opposing gun damage and death, with ties excluded.
This is a timing label, not an inference of rescue intent. V may
then survive the horizon or fall later. Separately forecast a trade
after K kills V. Fit on all pairs but the primary is preemption Brier
at the original injury edge against a direct head at the same inputs.

Branch on the four possible survival states from the full casualty
law. Within K dead, V alive, estimate a preemption probability.
Within both dead, first branch on a trade, then a preemption in
the absence of a trade. Use killer and timing forecasts to initialize
conditional odds. Detached and joint training. Development only.
"""

import numpy as np
from andraditenet16 import OUT, Lethal, Prior, future, run, setup, torch
from andraditenet16 import design as original
from andraditenet16 import path as curve
from monaziteear16 import REV, SPLIT, START, K, V, indices
from prehnitenet16 import compact
from torch.nn import functional as F

TEST = ("still", "wrong", "silent", "reverse", "flat")
EXTRA = 10
WIDTH = 24
SIZE = 50 * EXTRA


def path(s, k):
    return OUT / f"spodumenenet-{s}-{k}-local.npz"


def clocks(t):
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        harm = f["duel"][:, REV].reshape(-1, 10, 5).min(2)
    return np.minimum(t["dt"], harm).astype("i8")


def targets(t):
    return np.concatenate([future(t), np.stack([clocks(t), t["dt"]], 2)], -1)


def design(t, u, state, k):
    args, flags, steps = original(t, u, state, "quiet" if k == "silent" else "curve")
    live = t["live"]
    # Order for u[ray] is shooter, target. V shoots back at K.
    ray = u["ray"][..., 3].copy()
    if k == "still":
        ray[:, :, 1:] = ray[:, :, :1]
    if k == "reverse":
        ray = ray[:, :, ::-1]
    if k == "wrong":
        other = indices(live)
        ray = ray[np.arange(len(live))[:, None], 5 * V + other[:, K] % 5]
    kit = state["base"][0][0][0]
    usable = kit[:, :, 8] * np.exp(-kit[:, :, 11] * 2)
    signal = t["signal"][:, :, 2:]
    fire = signal[:, :, :, 0].max(2)
    sound = signal[:, :, :, 4:].max((2, 3))
    if k == "silent":
        sound = sound * 0
    weight = ray * usable[:, V, None] * live[:, K, None]
    near = weight.max(2)

    def best(a):
        b = a.reshape(len(live), 2, 5, 5)
        # Exclude V from the set of teammates who can eliminate K.
        peak = b.max(2, keepdims=True)
        second = np.partition(b, -2, axis=2)[:, :, -2:-1]
        return np.where(peak == b, second, peak).reshape(len(live), 50)

    cover = np.stack([best(v) for v in weight.transpose(2, 0, 1)], 2)
    side = live.reshape(len(live), 2, 5).sum(2)
    valid = (side[:, V // 5] > 1) & live[:, V] & live[:, K]
    fields = np.stack(
        [
            near,
            near[:, REV],
            best(near * fire[:, V]),
            best(near * sound[:, V]),
            best(near * (t["pos"][:, V, 5, 14] <= 0)),
            valid,
        ],
        2,
    )
    h = np.concatenate([cover, fields], 2)
    assert h.shape == (len(live), 50, EXTRA)
    return args, np.c_[flags, h.reshape(len(live), -1)].astype("f"), steps


def logit(q):
    return torch.logit(q.clamp(0.001, 0.999))


class Rescue(Lethal):
    def __init__(self, *args):
        super().__init__(*args)
        self.correct = torch.nn.Parameter(torch.zeros(args[0], WIDTH, 6, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        n, m = live.shape[:2]
        core = torch.cat([offset[..., : -SIZE - 100], offset[..., -100:]], -1)
        base = super().forward(x, e, z, live, op, core)
        extra = offset[..., -SIZE - 100 : -100].reshape(n, m, 50, EXTRA)
        valid = extra[..., -1]
        (out, cond), _, _, dead = base
        energy, end, turn, dmg, reply, *_ = out
        with torch.set_grad_enabled(self.training and self.key == "joint"):
            both = (energy.softmax(-1) @ self.stats.T)[..., 10:35]
            both = torch.cat([both, both.reshape(n, m, 5, 5).transpose(-1, -2).flatten(-2)], -1)
            dk = dead.index_select(2, self.dk)
            dv = dead.index_select(2, self.dv)
            separate = (dk - both).clamp_min(0)
            # Given the death of K, how much probability belongs to
            # every gun opponent except V? Also compute the early part.
            p = end.softmax(-1)
            gun = p[..., :5] + p[..., 6:11]
            early = p[..., :5] * cond.exp()[..., :2].sum(-1)

            def allies(a):
                return (a.sum(-1).index_select(2, self.dk) - a.flatten(2).index_select(2, self.opposite)).clamp(0, 1)

            ally = allies(gun)
            soon = allies(early)
            fight = dmg.softmax(-1)[..., :2] * op[..., None]
            pressure = fight.reshape(n, m, 10, 5, 2).sum((3, 4)).index_select(2, self.dv)
            ret = reply.softmax(-1)[..., :2].sum(-1)
            move = turn.softmax(-1)[..., 0]
            f = torch.stack(
                [
                    torch.ones_like(ally),
                    ally,
                    soon,
                    dk,
                    dv,
                    both,
                    ret,
                    *fight.unbind(-1),
                    pressure,
                    move.index_select(2, self.dv),
                    move.index_select(2, self.dk),
                    logit(ally) * 0.25,
                    logit(dk) * 0.25,
                ],
                -1,
            )
            features = torch.cat([f, extra], -1)
            prior = logit(ally) if self.key != "flat" else 0 * ally
            r = logit(ret)
        a = (2 * features.flatten(1, 2) @ self.correct).reshape(n, m, 50, 6)
        safe = prior + a[..., 0] - 0.25
        trade = r + a[..., 1]
        later = prior + a[..., 2] - 2.5
        # Independent direct multinomial over the same outcomes.
        raw = F.pad(a[..., 3:] - 3.5, (0, 1))
        return base, (safe, later, trade, raw), (valid, separate, both, dk, dv, ally, ret)

    def loss(self, output, y, actor, hit, live, op):
        base, (safe, later, trade, raw), (valid, *_) = output
        main = super().loss(base, y, actor[..., :5], hit, live, op)
        who, _, _, _, _, clock, dt = actor.unbind(-1)
        cause = who.index_select(2, self.dk)
        ally = (cause < 12) & (cause % 6 < 5) & (cause % 6 != self.dv % 5)
        before = ally & (dt.index_select(2, self.dk) < clock.index_select(2, self.dv))
        returned = hit[..., 1] < 2
        both = hit[..., 2].bool()
        single = (cause < 12) & ~both

        def ce(p, t):
            return F.binary_cross_entropy_with_logits(p, t.float(), reduction="none")

        b = ce(safe, before) * single + ce(trade, returned) * both + ce(later, before) * (both & ~returned)
        label = torch.where(before, both.long(), 3 - returned.long())
        direct = -raw.log_softmax(-1).gather(-1, label[..., None]).squeeze(-1)
        return main + (0.35 * (b + direct) * valid).sum(2).mean(1).sum()

    def predict(self, output, offset, live, op):
        base, (safe, later, trade, raw), (valid, separate, both, dk, dv, ally, ret) = output
        p = super().predict(base, offset, live, op)
        a = safe.sigmoid()
        b = later.sigmoid()
        c = trade.sigmoid()
        u = dk * (1 - dv)
        v = dk * dv
        q = (
            torch.stack(
                [
                    a * separate,
                    b * (1 - c) * both,
                    c * both,
                    *raw.softmax(-1)[..., :3].unbind(-1),
                    a * u,
                    b * (1 - c) * v,
                    c * v,
                    dk * ally,
                    ret * both,
                    both,
                ],
                -1,
            )
            * valid[..., None]
        )
        return torch.cat([p, q.flatten(2)], 2)


def save(t, v, p):
    q = compact(t, v, p[:, :1695])
    a = p[:, 1695:].reshape(len(p), 50, 12)
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() < 1.0001
    assert (a[..., :3].sum(2) <= q["death"][:, K] + 2e-5).all()
    assert (a[..., 1:3].sum(2) <= a[..., 11] + 2e-5).all()
    return dict(
        **q,
        chain=a[..., :3],
        direct=a[..., 3:6],
        product=a[..., 6:9],
        ally=a[..., 9],
        previous=a[..., 10],
        joint=a[..., 11],
    )


if __name__ == "__main__":
    run(
        path,
        lambda s: ("chain", "joint") + (TEST if s == "strict" else ()),
        setup,
        design,
        Rescue,
        save,
        targets,
        1695 + 50 * 12,
        Prior,
    )
    for s in SPLIT:
        with np.load(path(s, "chain")) as a, np.load(curve(s, "curve")) as b:
            for k in ["death", "count", "wound"]:
                np.testing.assert_allclose(a[k], b[k], rtol=0, atol=2e-7)
