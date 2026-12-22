"""Diaspore. Predict the first damaging pair, lethality and reversals.

Forecast action within a second, then the first opposing gun damage by
five seconds. Given a unique damaging pair, model immediate conversion
(same tick), delayed conversion, reversal or anything else. A separate
residual distribution also handles ambiguous and absent hits. Forecast
survival, trade and net gain given the implied first kill. During
inference integrate across all possible pairs. Unconditional direct
heads see identical input features. Primary strict first immediate
lethal pair Brier for kit vs empty. Development, spectator only.
"""

import numpy as np
from cerussitephase16 import flow
from diasporefire16 import history
from diasporepool16 import design as armed
from lazulitenet16 import OUT, F, Net, run, torch
from petalitenet16 import tensor

MAIN = ("kit", "empty", "direct")
TEST = ("peer", "stale", "nofamily", "noclock", "noscope", "nohistory", "still", "veil", "silent", "inactive")


def path(s, k):
    return OUT / f"diasporehit-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = armed(z, b, k)
    gun, _, _ = history(z, b, 0)
    if k in ("silent", "nohistory"):
        gun = gun * 0
    add = tensor((gun * b["live"][..., None]).reshape(len(x), 2, 5, -1))
    peer = add.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1) * e[..., -1:]
    return torch.cat([x, add], -1), torch.cat([e[..., :-1], peer, e[..., -1:]], -1)


def flip(x):
    return x.reshape(*x.shape[:2], 2, 5, 5, 2).flip(2).transpose(3, 4).reshape_as(x)


def target(b):
    f = flow(b)
    hit = f["hit"]
    early = np.broadcast_to((b["action"] < 64)[:, None], hit.shape)
    instant = f["same"] & (b["lag"] == f["first"])[:, None]
    after = f["same"] & ~instant
    turn = f["turn"]
    back = turn[:, f["reverse"]]
    y = b["y"]
    assert not ((instant | after | turn) & ~hit).any()
    return np.stack(
        [early, hit, instant, after, turn, f["rest"], y[..., 0], y[..., 1], y[..., 2], y[..., 3], back, y[..., 5]], -1
    )


class Damage(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        off = (
            [-3.0]
            + [-3.4, -4.1]
            + [0.2, 0.0]
            + [0.15, 0.0]
            + [-0.6, -0.7]
            + [-5.0, -6.0]
            + [1.9, 2.0]
            + [1.8, 2.0]
            + [1.4, 1.8]
        )
        off += [-3.7, -4.6, -5.0, -5.5, -4.0, -5.2, -4.3]
        self.offset = torch.tensor(off + [0.0] * (39 - len(off)), device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)
        return q[..., 0].logsumexp(2), q[..., 1:17], q[..., 17:24]


def objective(out, y, _):
    alarm, q, d = out
    start = y[..., 0, 0]
    clock = F.softplus(alarm) - alarm * start
    phase = torch.stack([start, 1 - start], -1)
    h, i, r, v, o, l, t, k = q.split(2, -1)
    hit, instant, delay, turn, rest, killed, live, trade, keep = y[..., 1:10].unbind(-1)

    def choice(v, label):
        return F.pad(v, (0, 0, 0, 1)).logsumexp(2) - (v * label[..., None]).sum(2)

    def binary(v, at, label):
        return (F.softplus(v) * at[..., None] - v * label[..., None]).sum(2)

    select = choice(h, hit)
    branch = binary(i, hit, instant)
    den = torch.logsumexp(torch.stack([r, v, v * 0], -1), -1)
    branch = branch + (den * (hit - instant)[..., None] - r * delay[..., None] - v * turn[..., None]).sum(2)
    other = choice(o, rest) * (1 - (instant + delay + turn).sum(2, keepdim=True))
    future = binary(l, killed, live) + binary(t, killed - live, trade) + binary(k, killed, keep)
    seq = clock + ((select + branch + other + 0.5 * future) * phase).sum(-1)
    direct = y[..., [1, 2, 3, 10, 6, 8, 9]]
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * direct).sum(2)).sum(-1)
    return (0.23 * raw + (0 if Damage.kind == "direct" else seq)).mean(1).sum()


def decode(out):
    alarm, q, d = out
    early = alarm.sigmoid()
    phase = torch.stack([early, 1 - early], -1).unsqueeze(2)
    h, i, r, v, o, l, t, k = q.split(2, -1)

    def choice(p):
        return F.pad(p, (0, 0, 0, 1)).softmax(2)[..., :50, :]

    hit = choice(h)
    now = hit * i.sigmoid()
    law = torch.stack([r, v, v * 0], -1).softmax(-1)
    delayed = (hit - now) * law[..., 0]
    back = flip((hit - now) * law[..., 1])
    linked = now + delayed + back
    killed = linked + (1 - linked.sum(2, keepdim=True)).clamp_min(0) * choice(o)
    traded = killed * (1 - l.sigmoid()) * t.sigmoid()
    kept = killed * k.sigmoid()

    def mix(x):
        return (phase * x).sum(-1)

    core = torch.stack([mix(a) for a in (hit, now, delayed, back, killed, traded, kept, killed * l.sigmoid())], -1)
    extra = torch.stack([(kept * phase)[..., 1], (killed * phase)[..., 1], (back * phase)[..., 1]], -1)
    return torch.cat([core, extra, choice(d)], -1)


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
    assert (q[..., 1:4].sum(2) <= q[..., 4] + 1.0e-6).all()
    assert (q[..., 5] + q[..., 7] <= q[..., 4] + 1.0e-6).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Damage, target, objective, decode, MAIN, TEST, design, output, short=True)
