"""Hiddenite. Will the first opposing gun hit after two seconds be fatal?

Freeze at impact. Require survival through 128 ticks, then an opposing
gun death at the exact tick of the first opposing firearm HP loss on
ticks 129 through 320. Include every initially live slot even if the
round ends early. Several shooters or bullets can share that tick.

Add logistic heads to the three-seed Prehnite model. Keep gradients
out of the backbone for these heads. Predict low HP (1 to 30) given
further damage with survival when above 30 now. Those already at most
30 stay low given survival. Forecast a later hit and fatal conversion
separately, mixing by predicted low HP. Compare to direct, plain and
injury-based conversion controls on identical inputs. Future states
are labels only. Development spectator study.
"""

import numpy as np
from cedarview16 import events
from monaziteear16 import SPLIT, development, tensor
from prehnitenet16 import OUT, Race, future, run, state, torch
from prehnitenet16 import design as previous
from prehnitenet16 import path as old
from torch.nn import functional as F


def path(s, k):
    return OUT / f"hiddenitenext-{s}-{k}-local.npz"


def target(t):
    hp = future(t)
    ev, fall, killer, gun = events(development()[0], t)
    r = t["r"][:, None]
    clock = t["clock"][:, None]
    slots = t["order"]
    d = fall[r, slots] - clock
    opponent = killer[r, slots]
    lethal = gun[r, slots] & (opponent >= 0) & (opponent // 5 != slots // 5) & (d > 128) & (d <= 320)
    e = ev[
        (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
        & (ev[:, 4] == 1)
        & (ev[:, 5] == 0)
        & (ev[:, 6] > 0)
    ]
    keys = np.sort((e[:, 0].astype("i8") * 10 + e[:, 3]) * 10**8 + e[:, 1])
    origin = (r.astype("i8") * 10 + slots) * 10**8 + clock
    gap = np.r_[keys, 10**16][np.searchsorted(keys, origin + 128, side="right")] - origin
    got = gap <= 320
    fatal = lethal & (gap == d)
    assert (gap > 128).all() and not (got & (hp[..., 1] == 0)).any()
    print("late hits, fatal", got.sum(), fatal.sum(), flush=True)
    return np.concatenate([hp, got[..., None], fatal[..., None], gap.clip(0, 999)[..., None]], -1).astype("i8")


def design(t, u, setup, key):
    args, prior, steps = previous(t, u, setup, "race")
    return args, np.c_[prior, t["pos"][:, :, 5, 5].astype("f")], steps


class Next(Race):
    def __init__(self, *args):
        super().__init__(*args)
        self.project = torch.nn.Parameter(torch.zeros(args[0], args[1] + 10, 10, device=self.bit.device))
        self.start = tensor(np.array([-0.4, -2, -0.5, 0, -3, -2, -0.5, -2, -0.5, 0], "f"))

    def forward(self, x, e, z, live, op, offset):
        base = super().forward(x, e, z, live, op, offset[..., :-10])
        (out, _), event, amount, death = base
        low = offset[..., -10:] <= 30
        risk = (out[3].softmax(-1)[..., :2] * op[..., None]).reshape(*live.shape, 5, 2).sum(3)
        extra = torch.stack(
            [
                torch.ones_like(death),
                low.float(),
                death,
                event.sigmoid(),
                amount.sigmoid(),
                out[2].softmax(-1)[..., 0],
                out[2].softmax(-1)[..., 1],
                risk[..., 0],
                risk[..., 1],
                (offset[..., -10:] - 30).abs() / 50,
            ],
            -1,
        )
        features = torch.cat([x, extra.detach()], -1)
        raw = self.start + (1.5 * features.flatten(1, 2) @ self.project).view(*live.shape, 10)
        return base, raw, low

    def loss(self, output, y, actor, hit, live, op):
        base, raw, _ = output
        main = super().loss(base, y, actor[..., :5], hit, live, op)
        start, end, got, fatal, _ = actor[..., 3:].unbind(-1)
        low = (end > 0) & (end <= 30)
        alive = end > 0
        hurt = alive & (end < start)
        cross, late, kill, weak, direct, flat, plain, contact, convert, attr = raw.unbind(-1)

        def loss(value, label, mask):
            return F.binary_cross_entropy_with_logits(value, label.float(), reduction="none") * mask

        extra = (
            loss(cross, low, hurt & (start > 30))
            + loss(late, got, alive)
            + loss(kill + weak * low, fatal, got)
            + loss(direct, fatal, live)
            + loss(flat, got, alive)
            + loss(plain, fatal, got)
            + loss(contact, got, alive)
            + loss(convert + attr * hurt, fatal, got)
        )
        return main + extra.sum(-1).mean(1).sum()

    def predict(self, output, offset, live, op):
        base, raw, low = output
        full = super().predict(base, offset[..., :-10], live, op)
        cross, late, kill, weak, direct, flat, plain, contact, convert, attr = raw.unbind(-1)
        hurt = base[1].sigmoid()
        survive = (1 - base[3]) * live
        vulnerable = torch.where(low, 1.0, hurt * cross.sigmoid())
        reach = survive * late.sigmoid()
        first = reach * kill.sigmoid().lerp((kill + weak).sigmoid(), vulnerable)
        simple = survive * flat.sigmoid() * plain.sigmoid()
        wear = survive * contact.sigmoid() * convert.sigmoid().lerp((convert + attr).sigmoid(), hurt)
        return torch.cat([full, survive * vulnerable, reach, first, direct.sigmoid() * live, simple, wear], -1)


def save(t, v, p):
    low, reach, first, direct, simple, wear = np.split(p[:, 1695:], 6, 1)
    assert (first <= reach + 1.0e-6).all()
    return dict(
        e=t["e"],
        r=t["r"],
        low=low,
        reach=reach,
        first=first,
        direct=direct,
        simple=simple,
        wear=wear,
        wound=p[:, 1675:1685],
        cost=p[:, 1685:1695],
    )


if __name__ == "__main__":
    run(path, lambda s: ("chain",), state, design, Next, save, target, 1755)
    for s in SPLIT:
        with np.load(path(s, "chain")) as a, np.load(old(s, "race")) as b:
            for name in ("wound", "cost"):
                np.testing.assert_allclose(a[name], b[name], rtol=0, atol=2.0e-7)
            assert np.all(a["low"] + b["death"] <= 1.0008)  # TF32 marginal, reconciled on load.
