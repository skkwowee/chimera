"""Exact distribution over helpers who reach a teammate's killer.

Development only. At Sumac's first strictly later decision, assign
probabilities to all sixteen subsets of the four possible helpers.
A participant gives or takes firearm damage involving the original
killer by death+128 ticks or round end. Allow nobody and mask absent
helpers. Product learns independent logits. Pair adds a symmetric
interaction to the log probability of every pair of participants.
Group adds a pooled message from the other living players. Direct
adds a firing auxiliary loss, Pulse instead marginalizes over firing
before scoring the sets. Every input comes from estimated past friendly
observations and public information, never actual future membership.

Given each candidate subset estimate the first helper, direction and
timing, the identity class of the trader and first helper survival.
Tie rules and eleven-state terminal classes match Sumac. Estimate
round win conditional on each class and sum over all possibilities at
inference. Observed subsets, times and survival only index training
losses. Each fold trains independently. Held forecasts only in outputs.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, augment, extension, features, folds
from beechview16 import sample
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from sumacnet16 import labels, roster, standard
from torch import nn
from torch.nn import functional as F

MAIN = ("product", "pair", "group", "direct", "pulse")
TEST = (
    "kit",
    "silent",
    "team",
    "wrong",
    "motion",
    "lag",
    "static",
    "far",
    "flat",
    "no_time",
    "no_order",
    "no_aim",
    "stale",
    "latest",
)
STEPS = 180
BATCH = 64
BIT = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype("f")
EDGE = np.einsum("si,sj->sij", BIT, BIT) * np.triu(np.ones((4, 4), "f"), 1)
MANY = BIT.sum(1) > 1


def path(s, key):
    return OUT / f"ebonynet-{s}-{key}-local.npz"


def target(t):
    k, loc, live, truth = labels(t)
    valid = (np.minimum(t["from_killer"], t["answer"]) < 999)[loc] & live
    index = valid @ (1 << np.arange(4))
    np.testing.assert_array_equal(BIT[index], valid)
    np.testing.assert_array_equal(MANY[index], truth[:, 1] >= 5)
    assert (truth[:, 0][index == 0] == 16).all()
    assert valid[index > 0, truth[index > 0, 0] // 4].all()
    return k, loc, live, np.c_[index, truth, (t["engaged"][loc] & live).astype(int)]


class Members(nn.Module):
    def __init__(self, n, width, zwidth, key):
        super().__init__()

        def weight(i, j, scale):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * scale / (i**0.5))

        def bias(size):
            return nn.Parameter(torch.zeros(n, 1, size, device=DEVICE))

        self.key = key
        self.a = weight(width, 48, 1.1)
        self.b = weight(48, 32, 1.0)
        self.pool = weight(48, 32, 0.50)
        self.out = weight(32, 56, 0.35)
        self.c = bias(48)
        self.d = bias(56)
        self.z = weight(zwidth, 24, 1.0)
        self.base = bias(24)
        self.w = weight(24, 1, 0.35)
        self.price = bias(11)
        self.bit = tensor(BIT)
        self.edge = tensor(EDGE.reshape(16, 16))
        self.many = tensor(MANY)
        self.start = tensor([-0.5, -0.8, 0.1, -0.3])
        self.end = tensor([0.0, 0.0, 0.4, -1.8, 0.1, -0.3])
        self.code = tensor(
            np.array({"flat": [0] * 4, "no_time": [0, 1, 0, 1], "no_order": [0, 0, 2, 2]}.get(key, [0, 1, 2, 3]))
        )
        self.pulse = key not in ("product", "pair", "group", "direct")

    def forward(self, x, live, z):
        n, m = z.shape[:2]
        base = F.silu(z @ self.z + self.base) @ self.w - 0.8
        a = F.silu(x.flatten(1, 2) @ self.a + self.c)
        a = F.dropout(a, 0.25, self.training) * live.reshape(n, m * 4, 1)
        v = a @ self.b
        if self.key == "group":
            team = a.view(n, m, 4, 48).sum(2) @ self.pool
            v = v + team.repeat_interleave(4, dim=1)
        h = (F.silu(v) @ self.out + self.d).view(n, m, 4, 56)
        shoot = h[..., 1] - 1.25
        value = h[..., 0] - 2.3
        if self.pulse:
            prob = shoot.sigmoid() * (h[..., 0] - 0.55).sigmoid() + (-shoot).sigmoid() * (h[..., 2] - 3.6).sigmoid()
            value = torch.logit(prob.clamp(1e-6, 1 - 1e-6))
        sets = value.masked_fill(~live, -1e4) @ self.bit.T
        if self.key == "pair":
            # Four channels for affinity and another four for exclusion.
            u = h[..., 3:7].tanh()
            v = h[..., 7:11].tanh()
            weights = u @ u.transpose(-1, -2) - v @ v.transpose(-1, -2)
            weights = weights + (h[..., 11, None] + h[..., None, :, 11]) * 0.5
            sets = sets + 0.5 * (weights.flatten(-2) @ self.edge.T)
        onset = h[..., 12:16] + self.start
        shift = h[..., 22:46].unflatten(-1, (4, 6))
        if self.key in ("flat", "no_order", "no_time"):
            shift = shift.index_select(3, self.code)
        terminal = (h[..., 16:22] + self.end).unsqueeze(3) + shift
        return sets, shoot, onset, terminal.flatten(2, 3), h[..., 46:52], base + 3 * self.price

    def conditional(self, index, onset, terminal, support):
        members = self.bit[index]
        others = (members.unsqueeze(-1) * support).sum(2, keepdim=True) - support
        adjustment = others.repeat_interleave(4, 2) * 0.5
        first = onset.masked_fill(~members.bool().unsqueeze(-1), -1e4).flatten(2)
        return first, terminal + adjustment

    def infer(self, values):
        sets, _, onset, terminal, support, win = values
        logits = onset.flatten(2).unsqueeze(2).masked_fill(~self.bit.repeat_interleave(4, 1).bool(), -1e4)
        move = logits.softmax(-1)
        effect = self.bit @ support
        base = terminal - 0.5 * support.repeat_interleave(4, 2)
        z = base.unsqueeze(2) + 0.5 * effect.unsqueeze(3)
        single = (move.unsqueeze(-1) * z[..., :4].softmax(-1)).sum(3)
        many = (move.unsqueeze(-1) * z.softmax(-1)).sum(3)
        single = single * (~self.many)[:, None]
        many = many * self.many[:, None]
        # Unconditional mass at the empty set never goes to an event.
        end = torch.cat([single, many], -1)[:, :, 1:]
        ps = sets.softmax(-1)
        q = torch.cat([ps[:, :, :1], (ps[:, :, 1:, None] * end).sum(2)], 2)
        v = (q * win.sigmoid()).sum(2, keepdim=True)
        return torch.cat([ps, q, v, move[:, :, 1:].flatten(2), end.flatten(2), win.sigmoid()], 2)


def fit(data, key, seed):
    x, z, live, truth, split = data
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(b), (STEPS, BATCH)) for b in tr]))
    w = tensor(tr.astype("f"))
    zm, zs = standard(z, w)
    mu, sigma = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    model = Members(n, x.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.14, fused=True)

    def run(b):
        return model(
            ((x[b] - mu[:, :, None]) * sigma[:, :, None]).clamp(-4, 4), live[b], ((z[b] - zm) * zs).clamp(-4, 4)
        )

    def ce(raw, target):
        return -F.log_softmax(raw, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    for b in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        sets, shoot, onset, terminal, support, win = run(b)
        tags = truth[b]
        group, first, result, won = tags[:, :, :4].unbind(2)
        start, end = model.conditional(group, onset, terminal, support)
        pos = first.clamp_max(15)
        given = end.gather(2, pos[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        goal = (result - 1 - 4 * (result >= 5)).clamp_min(0)
        reply = torch.where(result >= 5, ce(given, goal), ce(given[:, :, :4], goal.clamp_max(3)))
        loss = ce(sets, group) + (ce(start, pos) + reply) * (group > 0)
        if model.pulse or key == "direct":
            aux = F.binary_cross_entropy_with_logits(shoot, tags[:, :, 4:].float(), reduction="none")
            loss = loss + 0.5 * (aux * live[b]).sum(2)
        loss = loss + F.binary_cross_entropy_with_logits(
            win.gather(2, result[..., None]).squeeze(2), won.float(), reduction="none"
        )
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        pick = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
        valid = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        parts = []
        for b in pick.split(96, 1):
            parts.append(model.infer(run(b)))
        return torch.cat(parts, 1)[valid][tensor(np.argsort(np.where(te)[1]))]


def main():
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    d, a, t, m, f, h, _, _ = sample()
    k, loc, alive, y = target(t)
    ext = extension(d, a, t)
    z = tensor(roster(t, k, loc, alive, m, ext))
    live, truth = tensor(alive), tensor(y)
    for s in SPLITS:
        split = folds(d, t["r"][k], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            v = features(a, t, m, f, h, key)
            tag = {"kit": "roster", "static": "roster", "motion": "far", "no_aim": "roster", "lag": "roster"}.get(
                key, key
            )
            x = tensor(augment(v, ext, tag)[loc])
            data = x, z, live, truth, split
            p = torch.stack([fit(data, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert (p >= 0).all() and (p <= 1.000001).all() and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :16].sum(1), 1.0, atol=1e-6)
            np.testing.assert_allclose(p[:, 16:27].sum(1), 1.0, atol=1e-6)
            assert not ((p[:, :16] @ BIT) * ~alive).any()
            first = p[:, 28:268].reshape(-1, 15, 16)
            end = p[:, 268:418].reshape(-1, 15, 10)
            np.testing.assert_allclose(first.sum(2), 1.0, atol=1e-6)
            np.testing.assert_allclose(end.sum(2), 1.0, atol=1e-6)
            assert not (first * (1 - np.repeat(BIT[1:], 4, axis=1))).any()
            np.savez(
                path(s, key),
                e=t["e"][k],
                r=t["r"][k],
                sets=p[:, :16],
                final=p[:, 16:27],
                win=p[:, 27],
                first=first,
                end=end,
                price=p[:, 418:],
            )
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
