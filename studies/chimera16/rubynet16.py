"""Ruby. Race to break a tie and survival of the numerical advantage.

After an active opposing gun kill predict the first tick through +128
where the numerical margin changes relative to now. Use all positions
for training. At unique equalizers an improvement in margin is taking
the lead. Name the player who falls, source and timing through 32, 64
or 128 ticks, then whether that advantage exists at +128 and +512.
Carry the final roster forward at round end. All deaths on the same
tick count together. With several deaths on the decisive tick, use
the lower victim slot on the side losing ground and an unnamed source.
Only a lone opposing gun death has a named source. Include no change.
Primary strict three-class Brier at unique equalizers compares Race
with Direct. Race competes over all roles sequentially in time. Joint
normalizes all starting events together. Direct scores complete paths.
Development only. All clocks and cues at inference end at the kill.
"""

import time

import numpy as np
import torch
from nectarnet16 import DEVICE, OUT, SEEDS, SPLITS, Sequence, fit, load, make, task, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("race", "direct", "joint")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong")


def path(s, key):
    return OUT / f"rubynet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["i"])
    even = np.zeros(n, bool)
    lag = np.full(n, 129)
    victim = np.full(n, 10)
    source = victim.copy()
    end = np.full(n, 4)
    count = z["live"].reshape(n, 2, 5).sum(2)
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, k, gun, kind, _ = events[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        death = (k >= 0) & (kind == 1)
        even[j] = (death & (dt == 0)).sum() == 1 and count[j, 0] == count[j, 1]
        gone = (dt > 0) & (dt <= 512) & death
        if not gone.any():
            continue
        age, dead = dt[gone], k[gone]
        assert (age <= z["remaining"][j]).all() and z["live"][j, dead].all()
        lead = np.bincount(age, weights=np.where(dead < 5, -1.0, 1.0), minlength=513).cumsum()
        early = np.flatnonzero(lead[:129])
        if not len(early):
            continue
        u = early[0]
        losing = int(lead[u] > 0)
        hit = gone & (dt == u)
        v = k[hit & (k // 5 == losing)].min()
        if hit.sum() == 1:
            a = x[hit].item()
            if a >= 0 and a // 5 != losing and gun[hit].item() > 0:
                assert z["live"][j, a]
                source[j] = a
        lag[j], victim[j] = u, v
        end[j] = 2 * int(lead[128] * lead[u] > 0) + int(lead[512] * lead[u] > 0)
    valid = lag <= 128
    label = np.where(source == 10, 5, source % 5)
    phase = np.searchsorted([32, 64, 128], lag)
    code = np.where(valid, ((phase * 10 + victim) * 6 + label) * 4 + end, 720)
    print(
        "clock,even,changes,named",
        np.bincount(phase),
        even.sum(),
        (valid & even).sum(),
        (even & (source < 10)).sum(),
        flush=True,
    )
    return dict(code=code[:, None], lag=lag, victim=victim, source=source, end=end, valid=valid, even=even, phase=phase)


class Race(Sequence):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.race = nn.Parameter(torch.randn(n, 32, 15, device=DEVICE) * 0.055)
        self.misc = nn.Parameter(torch.randn(n, 24, 15, device=DEVICE) * 0.055)
        self.bias = nn.Parameter(torch.zeros(n, 1, 3, 1, device=DEVICE))
        self.cost = tensor(np.array([-5.0, -5.45, -4.85], "f").reshape(3, 1))
        self.ending = tensor(
            np.array([[-1.8, -2.6, -1.4, 0.0], [-2.0, -2.8, -1.3, 0.0], [-2.5, -3.0, -1.2, 0.0]], "f").reshape(3, 1, 4)
        )

    def onset(self, start):
        if self.key == "joint":
            return F.pad(start.flatten(-2), (0, 1)).log_softmax(-1)
        a, b, c = F.pad(start, (0, 1)).log_softmax(-1).unbind(-2)
        return torch.cat([a[..., :60], b[..., :60] + a[..., 60:], c + a[..., 60:] + b[..., 60:]], -1)

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        pairs = (h @ self.race).view(n, m, 10, 5, 3, 5)
        other = (a @ self.misc).view(n, m, 10, 1, 3, 5)
        legal = torch.cat([op.view(n, m, 10, 5), live[..., None]], 3).flatten(2)
        raw = torch.cat([pairs, other], 3).flatten(2, 3).transpose(2, 3)
        start = (raw[..., 0] + 4 * self.bias + self.cost).masked_fill(~legal[:, :, None], -1.0e4)
        fate = raw[..., 1:] + self.ending
        if self.key == "direct":
            return F.pad((start[..., None] + fate - 0.55).flatten(-3), (0, 1)).log_softmax(-1).unsqueeze(2)
        choice = self.onset(start)
        joint = choice[..., :180, None] + fate.log_softmax(-1).flatten(-3, -2)
        return torch.cat([joint.flatten(-2), choice[..., 180:]], -1).unsqueeze(2)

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
        return aux - 2.5 * logp.sum(2).mean(1).sum()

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
            assert pred.shape == (len(i), 722) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :721].reshape(-1, 1, 721)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :720].reshape(-1, 3, 2, 5, 6, 4).sum((1, 5))
            live = z["live"][i].reshape(-1, 2, 5)
            assert not edges[~live].any()
            assert not (edges[:, :, :, :5] * ~live[:, ::-1, None, :]).any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Race)
