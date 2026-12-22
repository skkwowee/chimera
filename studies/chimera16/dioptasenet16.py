"""Dioptase. Predict health carried out of a two-second fight.

For each slot learn whether it takes damage and stays alive, then
the fraction of its remaining HP lost in that case. Factor the first
probability through survival or predict it directly. Couple these
two heads to the predictions for incoming hits, gun deaths, return
kills and personal initiative. Use no observed future actions at
prediction. Same exposure network, three seeds and injury clocks
as Euclase Ready. Survey all ten players in development only.
"""

import numpy as np
from euclasenet16 import OUT, Ready, design, run, setup, summarize, torch
from euclasenet16 import path as base
from torch.nn import functional as F

MAIN = ("factor", "direct")
TEST = ("detach", "isolated", "quiet", "stale", "peer", "long")


def path(s, k):
    return OUT / f"dioptasenet-{s}-{k}-local.npz"


def future(t):
    # Labels only. Take the last available frame at or before the
    # deadline. An entire missing roster at a boundary falls back
    # to the preceding observation for living slots.
    e = t["e"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"][e], t["r"])
        np.testing.assert_array_equal(f["tick"][e], t["clock"])
        off = f["off"]
        x = f["x"][e, :, :, 5]
    k = (np.searchsorted(off, t["end"], side="right") - 1)[:, None]
    order = t["order"]
    row = np.arange(len(e))[:, None]
    current = x[row, np.searchsorted(off, 0), order]
    survive = t["live"] & (t["dt"] > 128)
    index = np.broadcast_to(k, order.shape).copy()
    hp = x[row, index, order]
    missing = survive & (hp == 0)
    index[missing] -= 1
    final = x[row, index, order] * survive
    assert (final[survive] > 0).all() and (final <= current).all()
    np.testing.assert_array_equal(current > 0, t["live"])
    print(
        "survivors, fallback, max gap",
        survive.sum(),
        missing.sum(),
        (t["end"][:, None] - off[index])[survive].max(),
        flush=True,
    )
    return np.stack([current, final], 2).astype(np.int64)


class Health(Ready):
    def __init__(self, *args):
        super().__init__(*args)
        n, da = args[:2]
        self.health = torch.nn.Parameter(torch.zeros(n, da + 8, 2, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        out, cond = super().forward(x, e, z, live, op, offset)
        energy, end, turn, dmg, reply, _, _ = out
        n, m = live.shape[:2]

        def total(a):
            return (a.softmax(-1)[..., :2] * op[..., None]).reshape(n, m, 10, 5, 2).sum(3)

        dead = energy.softmax(-1) @ self.bit
        hit = total(dmg)
        effects = torch.cat(
            [
                hit,
                total(reply),
                turn.softmax(-1)[..., :2],
                dead[..., None],
                torch.logit(dead.clamp(0.001, 0.999))[..., None],
            ],
            -1,
        )
        if self.key == "isolated":
            effects = effects * 0
        if self.key == "detach":
            effects = effects.detach()
        h = torch.cat([x, effects], -1).flatten(1, 2) @ self.health
        logits = (1.5 * h).reshape(n, m, 10, 2)
        event = logits[..., 0] - 2.2
        amount = logits[..., 1]
        return (out, cond), event, amount, dead

    def loss(self, output, y, actor, hit, live, op):
        base, event, amount, _ = output
        main = super().loss(base, y, actor[..., :3], hit, live, op)
        start, final = actor[..., 3:].unbind(-1)
        hurt = (final > 0) & (final < start)
        mask = live if self.key == "direct" else (final > 0)
        any_loss = F.binary_cross_entropy_with_logits(event, hurt.float(), reduction="none")
        frac = 1 - final / start.clamp_min(1)
        severity = F.binary_cross_entropy_with_logits(amount, frac, reduction="none")
        return main + 0.45 * (any_loss * mask + severity * hurt).sum(2).mean(1).sum()

    def predict(self, output, offset, live, op):
        base, event, amount, dead = output
        old = super().predict(base, offset, live, op)
        weight = live if self.key == "direct" else (1 - dead) * live
        wound = weight * event.sigmoid()
        return torch.cat([old, wound, wound * amount.sigmoid()], 2)


def save(t, v, p):
    q = summarize(t, v, p[:, :1675])
    q.update(wound=p[:, 1675:1685], cost=p[:, 1685:])
    assert (q["cost"] <= q["wound"]).all() and not q["wound"][~t["live"]].any()
    return {
        k: a.astype("f") if a.dtype.kind == "f" else a
        for k, a in q.items()
        if k not in ("direct_reply", "time", "gun", "both", "set_loss", "early")
    }


if __name__ == "__main__":
    run(path, lambda s: MAIN + (TEST if s == "strict" else ()), setup, design, Health, save, future, 1695)
    with np.load(path("strict", "detach")) as a, np.load(base("strict", "ready")) as b:
        for k in ("count", "death", "hit", "reply", "turn", "head"):
            np.testing.assert_allclose(a[k], b[k].astype("f"), rtol=0, atol=2e-7)
