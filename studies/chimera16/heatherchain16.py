"""Heather. First loss, attribution and return risk.

Choose the earliest death (all causes) within two seconds of a kill,
tie to low slot, time in ticks 1..64 or 65..128. Name an opposing
shooter only when the victim's first personal firearm kill/death
uniquely identifies that shooter on the death tick. Otherwise use
unknown. For every other live actor, model loss by the same deadline,
with different logits for the first casualty's teammates, opponents
and credited killer. Reprisal here includes a killer dying for any
reason. It need not be a firearm trade. Held predictions integrate all
first losses and possible shooters. No future action is an input.

Neutral collapses the killer and other opponent categories. Untimed
removes the timing dependence only in the response. Keep first and
auxiliary losses unchanged. Compare the exact joint distribution to
Heather and to the distribution with its own frozen marginals.
"""

import time

import numpy as np
import torch
from heathernet16 import DEVICE, OUT, SEEDS, SPLITS, STATES, Losses, fit, inputs, load, tensor
from heathernet16 import target as previous
from torch import nn
from torch.nn import functional as F

MAIN = ("sequence", "neutral", "untimed")
TEST = ("quiet", "still")


def path(s, key):
    return OUT / f"heatherchain-{s}-{key}-local.npz"


def labels(z, v):
    d = np.where(z["live"], z["lost"], 129)
    index = np.arange(len(d))
    a = d.argmin(1)
    lag = d[index, a]
    first = np.where(lag <= 128, a + 10 * (lag > 64), 20)
    tag = v["role"][index, a]
    known = (lag <= 128) & (tag >= 5) & (tag < 10) & (v["dt"][index, a] == lag)
    source = np.where(known, tag - 5, 5)
    shooter = np.where(known, source + 5 * (1 - a // 5), 10)
    assert z["live"][index[known], shooter[known]].all()
    return first, source, shooter


def target(z, v):
    y, actor, code = previous(z, v)
    return y, actor, torch.cat((code[:, None], tensor(np.stack(labels(z, v), 1))), -1)


class Sequence(Losses):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.06)

        self.opening = w(24, 2)
        self.after = w(24, 6)
        self.credit = w(32, 2)
        self.slot = torch.arange(10, device=DEVICE)
        self.opponent = self.slot[None, :] // 5 != self.slot[:, None] // 5
        self.diagonal = torch.eye(10, dtype=torch.bool, device=DEVICE)
        self.bias = tensor(np.array([[-2.6, -2.6, -1.4], [-3.0, -3.0, -2.3]], "f"))

    def energies(self, h, a, live, op):
        n, m = live.shape[:2]
        first = (a @ self.opening).view(n, m, 10, 2).masked_fill(~live[..., None], -1.0e4)
        first = F.pad(first.transpose(-1, -2).flatten(-2) - 3.1, (0, 1))
        source = (h @ self.credit).view(n, m, 50, 2).masked_fill(~op[..., None], -1.0e4)
        source = F.pad(source.view(n, m, 10, 5, 2).permute(0, 1, 4, 2, 3) + 3, (0, 1))
        future = (a @ self.after).view(n, m, 10, 2, 3).transpose(2, 3) + self.bias[:, None, :]
        if self.key == "untimed":
            future = future.mean(2, keepdim=True).expand_as(future)
        if self.key == "neutral":
            future = torch.cat([future[..., :2], future[..., 1:2]], -1)
        return first, source, future

    def loss(self, out, y, actor, hit, live, op):
        (first, source, future), hp, gun, fate, fire, win = out
        code, ix, killer, src = hit.unbind(-1)
        known = ix < 20

        def ce(q, k):
            return -q.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        chosen = source.flatten(2, 3).gather(2, ix.clamp_max(19)[..., None, None].expand(*ix.shape, 1, 6)).squeeze(2)
        v = ix % 10
        clock = (ix // 10).clamp_max(1)
        role = (self.slot // 5 != v[..., None] // 5).long() + (self.slot == src[..., None]).long()
        use = future.flatten(3, 4).gather(2, clock[..., None, None].expand(*ix.shape, 1, 30)).squeeze(2)
        logits = use.unflatten(-1, (10, 3)).gather(-1, role[..., None]).squeeze(-1)
        later = F.binary_cross_entropy_with_logits(logits, self.subsets.T[code], reduction="none")
        other = (later * live * (self.slot != v[..., None])).sum(-1)
        start = ce(first, ix) + known * (ce(chosen, killer) + other)
        touch, end, who, shot = actor.unbind(-1)
        aux = 0.52 * ce(hp, touch) + 0.42 * ce(gun, who) + 0.3 * ce(fate, end) + 0.24 * ce(fire, shot)
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        return (start + (aux * live).sum(2) + 0.38 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        (first, source, future), _, gun, fate, _, win = out
        n, m = live.shape[:2]
        start = first.softmax(-1)
        cases = start[..., :20].view(n, m, 2, 10, 1)
        cred = source.softmax(-1)
        # Query the conditional mixture for each loss pattern. Given a
        # known killer, just one opponent switches its Bernoulli rate.
        # Integrating this one-site replacement gives a linear correction
        # in the binary loss mask, avoiding a dense shooter dimension.
        same, other, killer = future.clamp(-12, 12).unbind(-1)
        base = torch.where(self.opponent, other[..., None, :], same[..., None, :])
        base = base.masked_fill(~live[:, :, None, None, :], -1e4)
        base = base.masked_fill(self.diagonal, 0)
        mix = start[..., 20:] * F.pad(torch.ones(1, device=DEVICE), (0, 1023))
        # Slice by time to bound peak memory.
        for t in range(2):
            logit = base[:, :, t]
            valid = self.subsets.bool()[None, None]
            score = (logit @ self.subsets).masked_fill(~valid, -1e4)
            plain = score.softmax(-1)
            w = cred[:, :, t, :, :5].repeat(1, 1, 1, 2) * self.opponent
            survive = torch.exp(F.logsigmoid(-killer[:, :, t]) - F.logsigmoid(-other[:, :, t]))
            die = torch.exp(F.logsigmoid(killer[:, :, t]) - F.logsigmoid(other[:, :, t]))
            zero = (w * survive[:, :, None, :]) @ (1 - self.subsets)
            adjust = (w * die[:, :, None, :]) @ self.subsets
            comp = plain * (zero + adjust + cred[:, :, t, :, 5:6])
            comp = comp / comp.sum(-1, keepdim=True).clamp_min(1.0e-12)
            mix = mix + (cases[:, :, t] * comp).sum(2)
        state = torch.cat([gun.softmax(-1), fate.softmax(-1)], -1) * live[..., None]
        detail = cases * cred
        return torch.cat([mix, state.flatten(2), win.sigmoid()[..., None], detail.flatten(2)], -1)


def run(models, tests, model, destination, make):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    labels = target(z, v)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            idx = np.flatnonzero(te.any(0))
            assert p.shape == (len(idx), 1305) and np.isfinite(p).all() and p.min() >= 0
            law = p[:, :1024]
            np.testing.assert_allclose(law.sum(1), 1, atol=2.0e-6)
            assert not (law @ STATES)[~z["live"][idx]].any()
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Sequence, path, inputs)
