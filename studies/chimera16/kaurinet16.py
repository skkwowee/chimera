"""Kauri · the first exchange, the next casualty and the trade.

Primary fixed before fitting. Compare Link against Direct by strict
all-clock directed first kill Brier including no death. Both estimate
which of ten players will fire first, the first exchange across all
50 directed pairs and two time bins, a direct kill readout, possible
trades, trader survival and auxiliary player outcomes. Link also learns
which of four things follows the first exchange. No attributed kill,
same direction kill, reverse kill, different pair. Other distributes
mass according to the direct head excluding that unordered duel. At
inference integrate all exchanges. The training label for the first
exchange never enters a held prediction. A second control Inset takes
the direct readout trained inside Link. Pure removes exchange loss.

Micro features add four-tick aim, translation and recoil and two-tick
aim history. Coarse blanks them. Rotate reassigns them to living peers,
retaining current Iroko pose. Other controls reuse Iroko's listener,
motion and explicit sight ablations. Static preserves the short weapon
features, including traces of motion. All inputs are spectator only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from irokonet16 import features as base
from kauribank16 import FILE, REV
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("link", "direct", "coarse")
TEST = ("pure", "flat", "rotate", "silent", "wrong", "team", "old", "static", "reverse", "swap", "no_view", "solo")
STEPS = 132
BATCH = 48


def path(s, key):
    return OUT / f"kaurinet-{s}-{key}-local.npz"


def features(t, g, key):
    x, _, e = base(t, key)
    a = g["actor"]
    m = g["micro"]
    if key == "rotate":
        b = np.arange(len(m))[:, None]
        p = t["peer"]
        a = a[b, p]
        m = m[b, 5 * p[:, V] + p[:, K] % 5]
    if key == "coarse":
        m = m * 0
        a = a * 0
    e = torch.cat([e.flatten(1, 2), tensor(m), tensor(m[:, REV])], -1)
    return torch.cat([x, tensor(a)], -1), e


class Duel(nn.Module):
    def __init__(self, n, key):
        super().__init__()

        def w(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        def bias(k):
            return nn.Parameter(torch.zeros(n, 1, k, device=DEVICE))

        self.actor = w(40, 32)
        self.a = bias(32)
        self.team = w(32, 32, 0.32)
        self.local = w(32, 32)
        self.player = w(32, 16, 0.32)
        self.pair = w(96, 32)
        self.b = bias(32)
        self.edge = w(32, 16, 0.28)
        self.side = w(32, 16, 0.28)
        self.key = key
        self.k = tensor(K)
        self.v = tensor(V)
        self.rev = tensor(REV)
        self.slot = tensor(np.arange(5))
        self.prior = tensor([-2.0, -2.3, -2.3, -3.0, -3.0, -2.5, -3.0, -4.8, -3.6, -3.6])
        self.switch = tensor([0.0, 0.85, -0.8, -1.0])
        self.early = tensor([-5.0, -4.2])
        self.independent = key in ("pure", "direct")

    def forward(self, x, e, live, valid):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.actor + self.a), 0.18, self.training) * live.reshape(n, m * 10, 1)
        h = a @ self.local
        if self.key != "solo":
            z = a.view(n, m * 2, 5, 32).sum(2) @ self.team
            h = h + z.repeat_interleave(5, 1)
        actor = (F.silu(h) @ self.player).view(n, m, 10, 16)
        player = actor[..., :10] + self.prior
        fire = F.pad(player[..., 8:10].masked_fill(~live[..., None], -1e4).flatten(2), (0, 1))
        hidden = F.silu(e.flatten(1, 2) @ self.pair + self.b)
        logits = (hidden @ self.edge).view(n, m, 50, 16)
        v = actor[:, :, self.v, 10:13]
        k = actor[:, :, self.k, 13:]
        pair = logits[..., :3] + v + k
        exchange = F.pad((pair[..., :2] + self.early).masked_fill(~valid[..., None], -1e4).flatten(2), (0, 1))
        kill = F.pad((pair[..., 2] - 5.2).masked_fill(~valid, -1e4), (0, 1))
        # First exchange features are ordered target then source.
        shift = (F.silu(hidden) @ self.side).view(n, m, 50, 16)
        raw = (logits[..., 3:11] + shift[..., :8]).view(n, m, 50, 2, 4)
        if self.key == "flat":
            raw = raw.mean(3, keepdim=True).expand_as(raw)
        outcomes = raw + self.switch
        other = outcomes[..., 3].masked_fill((valid.sum(2) <= 2)[..., None, None], -1e4)
        fate = torch.cat([outcomes[..., :3], other[..., None]], 4).flatten(2, 3)
        answer = logits[..., 11] - 3.35
        survival = logits[..., 12] + 2.0
        return player[..., :8], fire, exchange, kill, fate, answer, survival

    def respond(self, answer, life, valid, edge):
        k = self.k[edge]
        ids = 5 * k[..., None] + self.slot
        ok = valid.gather(2, ids) & (self.v[edge][..., None] % 5 != self.slot)
        return F.pad(answer.gather(2, ids).masked_fill(~ok, -1e4), (0, 1)), life.gather(2, ids)

    def loss(self, out, live, valid, y, labels):
        actor, fire, exchange, kill, fate, answer, survival = out
        start, gun, edge, goal, reply, safe = y.unbind(2)

        def ce(p, t):
            return -p.log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

        loss = ce(kill, edge) + 0.36 * ce(fire, gun)
        if self.key != "pure":
            loss = loss + ce(exchange, start)
        if not self.independent:
            cond = fate.gather(2, start.clamp(max=99)[..., None, None].expand(-1, -1, 1, 4)).squeeze(2)
            loss = loss + ce(cond, goal) * (start < 100)
        other, life = self.respond(answer, survival, valid, edge.clamp(max=49))
        stable = life.gather(2, reply.clamp(max=4)[..., None]).squeeze(-1)
        loss = loss + ce(other, reply) * (edge < 50) + F.softplus((1.0 - 2.0 * safe) * stable) * (reply != 5)
        aux = F.binary_cross_entropy_with_logits(actor, labels, reduction="none").sum(-1)
        return (loss + 0.42 * (aux * live).sum(-1) / live.sum(-1)).mean(1).sum()

    def predict(self, out, live, valid):
        actor, fire, exchange, kill, fate, answer, life = out
        n, m = kill.shape[:2]
        first = exchange.softmax(-1)
        direct = kill.softmax(-1)
        if self.independent:
            mass = direct[..., :50]
            p = direct
            branch = torch.zeros_like(fate)
        else:
            branch = fate.softmax(-1) * first[..., :100, None]
            same = branch[..., 1].view(n, m, 50, 2).sum(-1)
            back = branch[..., 2].view(n, m, 50, 2).sum(-1)
            rest = branch[..., 3].view(n, m, 50, 2).sum(-1)
            idx = torch.arange(50, device=DEVICE)
            block = (idx[None] == idx[:, None]) | (idx[None] == self.rev[:, None])
            mix = kill[..., None, :50].masked_fill(block, -1e4).softmax(-1)
            mass = same + back[:, :, self.rev] + (mix * rest[..., None]).sum(2)
            p = torch.cat([mass, (branch[..., 0].sum(2) + first[..., -1])[..., None]], -1)
        ids = self.k[:, None] * 5 + self.slot
        ok = valid[:, :, ids] & (self.v[:, None] % 5 != self.slot)
        raw = answer[:, :, ids].masked_fill(~ok, -1e4)
        trade = F.pad(raw, (0, 1)).softmax(-1)[..., :5] * mass[..., None]
        credit = trade.view(n, m, 2, 25, 5).sum(3).flatten(2)
        survived = (trade * life[:, :, ids].sigmoid()).view(n, m, 2, -1).sum(3)
        yes = credit.view(n, m, 2, 5).sum(3)
        no = mass.view(n, m, 2, 25).sum(3) - yes
        end = torch.cat([p[..., 50:], torch.stack([no, survived, yes - survived], -1).flatten(2)], -1)
        return torch.cat(
            [
                p,
                first,
                branch.sum(2),
                end,
                credit,
                fire.softmax(-1),
                (actor.sigmoid() * live[..., None]).flatten(2),
                direct,
                branch.flatten(2),
            ],
            -1,
        )


def fit(x, e, live, valid, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * valid).flatten(1))
    model = Duel(len(tr), key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            live[k],
            valid[k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), live[k], valid[k], y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = []
        for k in idx.split(48, 1):
            p = model.predict(run(k), live[k], valid[k])
            result.append(p if key == "link" else p[:, :, :325])
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(t["r"], g["r"])
    d = development()[0]
    valid = t["live"][:, V] & t["live"][:, K]
    args = (
        tensor(t["live"]),
        tensor(valid),
        tensor(np.c_[g["start"], g["gun"], g["kill"], g["result"], t["reply"], np.isin(t["end"], [2, 5])]),
        tensor(t["targets"]),
    )
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = features(t, g, key)
            p = torch.stack([fit(x, e, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 51), (51, 152), (156, 163), (173, 194), (274, 325)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2.0e-6)
            if key not in ("pure", "direct"):
                np.testing.assert_allclose(p[:, 152:156].sum(1), 1 - p[:, 151], atol=2.0e-6)
            assert not p[:, :50][~valid].any()
            assert not p[:, 163:173][~t["live"]].any()
            np.testing.assert_allclose(p[:, 163:173].sum(1), p[:, [158, 159, 161, 162]].sum(1), atol=1.0e-6)
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
