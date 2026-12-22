"""Quartz. When a side loses ground, who restores it?

At a development gun kill, forecast both teams separately. For each
side the first loss of numerical margin relative to now includes all
subsequent causes of death, collapsing events on the same tick. The
horizon is eight seconds or round end. Name the fallen player, their
opposing gun killer or other, and time (1..128 or 129..512 ticks).
Take the lowest victim slot on a tie. Four endings after a loss.
Never recovered, recovered but down again by the deadline, back to
at least the starting margin at the deadline with that gun killer
falling on the first recovery tick, or back otherwise. A side can
regain ground while still behind if initially trailing. Evaluate
the leading team in 5v4 openings as the primary development sample.
Summed Brier over all 241 classes. Relay vs Direct. Both can use
learned estimates from every surviving ally against the killer.
Solo disables this extra exchange across allies. No causal claims.
"""

import time

import numpy as np
import torch
from nectarnet16 import DEVICE, OUT, SEEDS, SPLITS, Sequence, fit, load, make, task, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("relay", "direct", "solo")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong")


def path(s, key):
    return OUT / f"quartznet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["i"])
    lag = np.full((n, 2), 513)
    victim = np.full((n, 2), 10)
    source = victim.copy()
    back = lag.copy()
    end = np.full((n, 2), 4)
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, k, gun, kind, _ = events[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gone = (dt > 0) & (dt <= 512) & (k >= 0) & (kind == 1)
        if not gone.any():
            continue
        age, actor, killed, w = dt[gone], x[gone], k[gone], gun[gone]
        assert (age <= z["remaining"][j]).all()
        assert z["live"][j, killed].all()
        clock, ix = np.unique(age, return_inverse=True)
        lead = np.bincount(ix, weights=np.where(killed < 5, -1.0, 1.0)).cumsum()
        for side, diff in enumerate((lead, -lead)):
            l = clock[diff < 0]
            if not len(l):
                continue
            first = l[0]
            v = killed[(age == first) & (killed // 5 == side)].min()
            g = actor[(age == first) & (killed == v) & (actor >= 0) & (actor // 5 != side) & (w > 0)]
            b = g.min() if len(g) else 10
            assert b == 10 or z["live"][j, b]
            lag[j, side], victim[j, side], source[j, side] = first, v, b
            r = clock[(clock > first) & (diff >= 0)]
            if not len(r):
                end[j, side] = 0
            else:
                back[j, side] = r[0]
                same = ((age == r[0]) & (killed == b)).any()
                end[j, side] = 1 if diff[-1] < 0 else (2 if same else 3)
    valid = lag <= 512
    gun = np.where(source == 10, 5, source % 5)
    code = np.where(valid, ((victim % 5 * 6 + gun) * 2 + (lag > 128)) * 4 + end, 240)
    print("loss,other,ending", valid.sum(), (valid & (source == 10)).sum(), np.bincount(end[valid]), flush=True)
    return dict(code=code, lag=lag, victim=victim, source=source, back=back, end=end, valid=valid)


class Relay(Sequence):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.drop = nn.Parameter(torch.randn(n, 32, 12, device=DEVICE) * 0.06)
        self.misc = nn.Parameter(torch.randn(n, 24, 10, device=DEVICE) * 0.06)
        self.same = torch.eye(5, dtype=torch.bool, device=DEVICE).view(1, 1, 1, 5, 5, 1, 1)
        self.prices = tensor(np.array([[0, -2.4, -1.9, -1.7], [0, -3.2, -2.2, -2.3]], "f"))
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 2, device=DEVICE))
        self.loadings = nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 2, 4, device=DEVICE))
        self.gain = tensor(np.array([0.0, 0.15, 0.50, 0.10], "f"))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        legal = op.view(n, m, 2, 5, 5)
        raw = (h @ self.drop).view(n, m, 2, 5, 5, 12)
        misc = (a @ self.misc).view(n, m, 2, 5, 1, 10)
        out = torch.cat([raw[..., :10], misc], 4)
        allowed = torch.cat([legal, live.view(n, m, 2, 5, 1)], 4)
        start = out[..., :2] + 4 * self.bias - 4.7
        start = start.masked_fill(~allowed[..., None], -1.0e4)
        cover = raw[..., 10:].masked_fill(~legal[..., None], -1.0e4)
        options = cover.unsqueeze(3).masked_fill(self.same, -1.0e4)
        support = F.pad(options.amax(4).clamp(-4.0, 4.0), (0, 0, 0, 1))
        convert = out[..., 2:].unflatten(-1, (2, 4)) + self.prices
        convert = convert + support[..., None] * (self.gain + 4 * self.loadings) * (self.key != "solo")
        convert[..., 5, :, 2] = -1.0e4
        if self.key == "direct":
            return F.pad((start[..., None] + convert - 0.45).flatten(-4), (0, 1)).log_softmax(-1)
        choice = F.pad(start.flatten(-3), (0, 1)).log_softmax(-1)
        joint = choice[..., :60, None] + convert.log_softmax(-1).flatten(-4, -2)
        return torch.cat([joint.flatten(-2), choice[..., 60:]], -1)

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]

        def pair(w, k):
            q = (h @ w).view(n, m, 50, k).masked_fill(~op[..., None], -1.0e4)
            return F.pad(q.view(n, m, 10, 5, k).transpose(-2, -1).flatten(-2) - 4.5, (0, 1))

        return self.event(h, a, live, op), pair(self.events, 8), pair(self.source, 2), core[1], None, core[2]

    def loss(self, out, y, actor, hit, live, op):
        dummy = live[..., None].float() * 0.0
        aux = super().loss((dummy, *out[1:]), y, actor, torch.zeros_like(actor[..., 0]), live, op)
        logp = out[0].gather(-1, hit[..., None]).squeeze(-1)
        return aux - 1.8 * logp.sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        return torch.cat([out[0].exp().flatten(2), out[-1].sigmoid()[..., None]], -1)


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
            assert pred.shape == (len(i), 483) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :482].reshape(-1, 2, 241)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :240].reshape(-1, 2, 5, 6, 8).sum(4)
            live = z["live"][i].reshape(-1, 2, 5)
            assert not edges[~live].any()
            assert not (edges[:, :, :, :5] * ~live[:, ::-1, None, :]).any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Relay)
