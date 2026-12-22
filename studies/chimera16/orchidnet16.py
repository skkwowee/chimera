"""Orchid. Who hits first and who gets out of the exchange?

At active development gun kills, predict for every surviving player
their first opposing gun HP exchange over the next three seconds.
The partner can be any living opponent. Distinguish early and late
(1..63 versus 64..192), dealing first, taking first before discharging
a gun and taking first after or on the first shot tick. Ties between
different directed exchanges are grouped with no unique exchange.

Six endings through +192 or round end. Kill this opponent and live,
kill and die, die to them, die otherwise, live with a teammate
finishing them, live otherwise. Both dying credits the named killer
first. Forecast all legal paths at once. Flow predicts the encounter
then the outcome given the opposing player, time and direction.
Apart drops time and direction from outcome. Direct scores all paths
with one softmax. Compare Flow with Direct on summed 181-class Brier
on quiet teammates of the victim as defined by Nectar. Mean within
each eligible pause. Cues and geometry are spectator estimates only.
"""

import time

import numpy as np
import torch
from dahliabank16 import REV, K
from nectarnet16 import DEVICE, OUT, SEEDS, SPLITS, Sequence, fit, load, make, task, tensor
from nectarnet16 import targets as base
from torch import nn
from torch.nn import functional as F

MAIN = ("flow", "direct", "apart")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong")


def path(s, key):
    return OUT / f"orchidnet-{s}-{key}-local.npz"


def targets(z):
    t = base(z)
    n = len(z["i"])
    both = np.concatenate([t["hurt"].reshape(n, 10, 5), t["hurt"][:, REV].reshape(n, 10, 5)], 2)
    lag = both.min(2)
    label = both.argmin(2)
    unique = (both == lag[:, :, None]).sum(2) == 1
    actor = np.arange(10)
    slot = label % 5
    foe = slot + 5 * (actor < 5)
    row = np.arange(n)[:, None]
    kind = np.where(label < 5, 0, 1 + (t["first"] <= lag))
    late = lag >= 64
    kill = t["lethal"]
    own = kill[row, actor * 5 + slot] < 193
    reverse = kill[row, foe * 5 + actor % 5] < 193
    ally = kill.reshape(n, 2, 5, 5).min(2)[row, actor // 5, slot] < 193
    dead = t["dead"] <= 192
    status = np.select([own & ~dead, own, reverse, dead, ally], [0, 1, 2, 3, 4], default=5)
    code = np.where(unique, ((slot * 2 + late) * 3 + kind) * 6 + status, 180)
    live = z["active"][:, None] & z["live"]
    used = live & unique
    assert not (used & ~z["live"][row, foe]).any()
    assert not (used & own & reverse).any()
    assert not (used & reverse & ~dead).any()
    np.testing.assert_array_equal(lag[live].clip(max=129), z["first"][live])
    print("encounters", np.bincount(kind[used]), np.bincount(status[used]), flush=True)
    t.update(code=code, opp=foe, opening=lag, kind=kind, contact=unique, ending=status)
    return t


class ExchangePath(Sequence):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.exchange = nn.Parameter(torch.randn(n, 32, 18, device=DEVICE) * 0.06)
        self.baseline = nn.Parameter(torch.zeros(n, 1, 1, 1, 6, device=DEVICE))
        self.conversion = nn.Parameter(torch.zeros(n, 1, 1, 1, 6, 6, device=DEVICE))
        self.direction = tensor(
            np.array(
                [[1.1, -1.1, -0.3, -1.3, -1.1, 0], [-1.6, -3.0, 1.2, -1.1, -1.1, 0], [-0.9, -2.4, 1.0, -1.1, -1.0, 0]]
                * 2,
                "f",
            )
        )
        self.cost = tensor(np.array([0.0, -2.0, 0.0, -1.0, -1.0, -0.3], "f"))
        self.reverse = tensor(REV.copy())

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.exchange).view(n, m, 10, 5, 18)
        start, ending, sensitivity = raw.chunk(3, -1)
        contact = (start + 4 * self.baseline - 4.25).masked_fill(~op.view(n, m, 10, 5, 1), -1.0e4)
        scale = 1 + 0.5 * torch.tanh(sensitivity[..., None, :])
        fate = ending[..., None, :] + self.cost
        if self.key != "apart":
            fate = fate + scale * (self.direction - self.cost + 6 * self.conversion)
        else:
            fate = fate.expand(-1, -1, -1, -1, 6, -1)
        if self.key == "direct":
            joint = (contact[..., None] + fate - 2.55).flatten(-3)
            return F.pad(joint, (0, 1)).log_softmax(-1)
        choice = F.pad(contact.flatten(-2), (0, 1)).log_softmax(-1)
        joint = choice[..., :30, None] + fate.log_softmax(-1).flatten(-3, -2)
        return torch.cat([joint.flatten(-2), choice[..., 30:]], -1)

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]

        def pair(w, k):
            q = (h @ w).view(n, m, 50, k).masked_fill(~op[..., None], -1.0e4)
            return F.pad(q.view(n, m, 10, 5, k).transpose(-2, -1).flatten(-2) - 4.5, (0, 1))

        law = self.event(h, a, live, op)
        return law, pair(self.events, 8), pair(self.source, 2), core[1], None, core[2]


def run(models, tests, dest, model, build=make, make_task=task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 1811) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :1810].reshape(-1, 10, 181)
            np.testing.assert_allclose(p.sum(2), z["live"][i], atol=2.0e-6)
            edges = p[:, :, :180].reshape(-1, 50, 36).sum(2)
            assert not edges[~z["live"][i][:, K]].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, ExchangePath)
