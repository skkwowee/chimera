"""Viburnum. Joint casualty sets over all ten players after damage.

Freeze at +16 ticks. Forecast who will die during ticks 17..128, by
which gun opponent or another cause, and whether the victim falls at
least one second from now. A return kill requires an enemy firearm
kill followed by a surviving teammate shooting that killer dead, both
after the pause. Each pair also predicts early or late gun damage and
each actor predicts shot before harm, harm first or quiet. No actual
intermediate outcomes at inference.

Fixed primary on the strict development injury clocks is summed Brier
over all 1024 death sets vs the product with identical marginals.
A symmetric learned interaction links opponents. Similar latent
exposures link teammates. Normalize exactly over all sets of currently
living players. Compare to independently trained unary terms, pooled
interaction, no peer term, no opponent term, stale and reassigned
observations, and stationary paths. Use Ulmus normalization and
exclusions, including the player-disjoint sensitivity panel.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F
from tupelobank16 import BANK as EARLY
from tupelonet16 import targets
from ulmusbank16 import BANK, FILE, REV, K, V
from ulmusclean16 import CLEAN
from ulmusnet16 import inputs
from ulmusprior16 import PRIOR

STEPS, BATCH = 137, 40
MAIN = ("joint", "unary", "still")
TEST = ("cross", "allies", "global", "bare", "peer", "delay", "wrong", "team", "nosound", "nostep", "nogun")
BITS = 1 << np.arange(10)
SETS = ((np.arange(1024)[:, None] & BITS) > 0).astype("f")
I, J = np.triu_indices(5, 1)
MATE = np.r_[I, I + 5]
FRIEND = np.r_[J, J + 5]
A = np.r_[V[:25], MATE]
B = np.r_[K[:25], FRIEND]
STATS = np.c_[SETS, SETS[:, A] * SETS[:, B]].astype("f")


def path(s, key):
    return OUT / f"viburnumnet-{s}-{key}-local.npz"


def truth(t, u):
    k = u["killer"]
    death = k < 6
    late = t["dt"] >= 80
    who = np.where(death, k + late * 6, 12)
    pair = k[:, V] == K % 5
    helper = k[:, K]
    later = t["dt"][:, V] < t["dt"][:, K]
    live = t["dt"][np.arange(len(k))[:, None], 5 * (V // 5) + np.minimum(helper, 4)] > t["dt"][:, K]
    returned = pair & later & (helper < 5) & live
    assert not (returned & returned[:, REV]).any()
    both = death[:, V] & death[:, K]
    assert not (returned & ~both).any()
    assert (death <= t["alive"][:, :, 2]).all()
    return dict(
        index=death.astype(int) @ BITS,
        who=who,
        death=death,
        both=both,
        returned=returned,
        lag=np.where(returned, late[:, K].astype(int), 2),
        pair=pair,
    )


def labels(t, u, h):
    v = truth(t, u)
    onset = targets(t, h)[..., 0]
    y = np.c_[v["index"], t["won"]]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    return tensor(y), tensor(np.stack([v["who"], onset], -1)), tensor(np.stack([pairs, v["lag"], v["both"]], -1))


class Exchange(nn.Module):
    def __init__(self, n, da, de, dz, key):
        super().__init__()
        self.key = key

        def w(i, j, s=1.1):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (s / i**0.5))

        self.person = w(da, 48)
        self.prior = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))
        self.pair = w(de, 32)
        self.sender = w(48, 32, 0.7)
        self.receiver = w(48, 32, 0.7)
        self.gate = w(32, 32)
        self.risk = w(32, 9, 0.22)
        self.merge = w(80, 32)
        self.turn = w(32, 5, 0.25)
        self.team = w(64, 32)
        self.match = w(dz, 32, 0.45)
        self.head = w(32, 3, 0.2)
        self.couple = w(32, 8, 0.38)
        self.index = tensor(MATE)
        self.other = tensor(FRIEND)
        self.sign = tensor(np.array([-1, 1] * 4, "f"))
        self.rev = tensor(REV[:25])
        self.stats = tensor(STATS.T.copy())
        self.dv = tensor(V)
        self.dk = tensor(K)
        self.bit = tensor(SETS)

    def forward(self, x, e, z, live, op, offset):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.person + self.prior), 0.16, self.training)
        victim = (a @ self.receiver).reshape(n, m, 2, 5, 1, 32)
        enemy = (a @ self.sender).reshape(n, m, 2, 5, 32).flip(2).unsqueeze(3)
        pair = (e.flatten(1, 2) @ self.pair).reshape(n, m, 2, 5, 5, 32)
        msg = F.silu(pair + victim + enemy).reshape(n, m * 50, 32)
        msg = F.dropout(msg, 0.14, self.training)
        h = F.silu(msg @ self.gate) + msg
        pairout = (h @ self.risk).view(n, m, 50, 9)
        mask = op.view(n, m, 10, 5)
        shot = (pairout[..., :2] - 4.8).masked_fill(~op[..., None], -1.0e4)
        damage = F.pad(pairout[..., 2:4] - 3.8, (0, 1))
        group = h.view(n, m, 10, 5, 32).masked_fill(~mask[..., None], -1.0e4).amax(3)
        group = group * mask.any(-1, keepdim=True)
        p = F.silu(torch.cat([a, group.flatten(1, 2)], -1) @ self.merge) * live.view(n, m * 10, 1)
        unit = (p @ self.turn).view(n, m, 10, 5)
        ending = (
            torch.cat([shot.view(n, m, 10, 5, 2), unit[..., :2].unsqueeze(-2) - 6.5], -2).transpose(-1, -2).flatten(-2)
        )
        pooled = p.view(n, m, 2, 5, 32).sum(3).reshape(n, m, 64)
        t = F.dropout(F.silu(pooled @ self.team + z @ self.match), 0.22, self.training) @ self.head
        # First ten sufficient statistics are the individual deaths.
        solo = ending.logsumexp(-1).masked_fill(~live, -1.0e4)
        # Next 25 are cross-team pairs, then 20 within-team pairs.
        link = pairout[..., 4]
        cross = 2.5 * torch.tanh(0.4 * (link[..., :25] + link.index_select(-1, self.rev)))
        rel = (p @ self.couple).view(n, m, 10, 8)
        allied = (rel.index_select(2, self.index) * rel.index_select(2, self.other) * self.sign).sum(-1)
        allied = 1.5 * torch.tanh(allied)
        if self.key == "global":
            cross = t[..., 1:2].expand_as(cross)
            allied = t[..., 2:3].expand_as(allied)
        if self.key in ("unary", "allies"):
            cross = cross * 0
        if self.key in ("unary", "cross"):
            allied = allied * 0
        energy = torch.cat([solo, cross, allied], -1) @ self.stats
        return (
            energy,
            ending,
            unit[..., 2:],
            damage,
            F.pad(pairout[..., 5:7] - 2.4, (0, 1)),
            F.pad(pairout[..., 7:9] - 5.3, (0, 1)),
            offset[..., 0] + t[..., 0],
        )

    def loss(self, out, y, actor, hit, live, op):
        energy, end, turn, dmg, reply, direct, win = out

        def ce(x, k):
            return -x.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        who, onset = actor.unbind(-1)
        damage, chain, both = hit.unbind(-1)
        utter = ce(energy, y[..., 0])
        unit = ce(end, who.clamp_max(11)) * (who < 12) + 0.42 * ce(turn, onset) * live
        pair = 0.32 * ce(dmg, damage) * op + 0.55 * ce(reply, chain) * both + 0.4 * ce(direct, chain) * op
        value = F.binary_cross_entropy_with_logits(win, y[..., 1].float(), reduction="none")
        return (utter + unit.sum(-1) + pair.sum(-1) + 0.4 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        energy, end, turn, dmg, reply, direct, win = out
        mass = energy.softmax(-1)
        # Marginalize over all sets, preserving both-death probabilities.
        probs = mass @ self.stats.T
        dead = probs[..., :10]
        cross = probs[..., 10:35]
        both = torch.cat([cross, cross.view(*cross.shape[:2], 5, 5).transpose(-1, -2).flatten(-2)], -1)
        cause = end.softmax(-1) * dead[..., None]
        attack = dmg.softmax(-1)[..., :2] * op[..., None]
        link = reply.softmax(-1)[..., :2] * both[..., None]
        simple = direct.softmax(-1)[..., :2] * op[..., None]
        return torch.cat(
            [
                mass,
                cause.flatten(2),
                (turn.softmax(-1) * live[..., None]).flatten(2),
                attack.flatten(2),
                link.flatten(2),
                simple.flatten(2),
                win.sigmoid()[..., None],
            ],
            -1,
        )


def fit(args, target, prior, split, key, seed, network=Exchange, steps=STEPS):
    x, e, z, live, op = args
    y, actor, hit = target
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    xm, xs = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * op).flatten(1))
    zm, zs = standard(z, w)
    model = network(n, x.shape[-1], e.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (steps, BATCH)) for a in tr]))
    row = torch.arange(n, device=DEVICE)[:, None]

    def run(k):
        return model(
            ((x[k] - xm[:, :, None]) * xs[:, :, None]).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
            live[k],
            op[k],
            prior[row, k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k], actor[k], hit[k], live[k], op[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), prior[row, k], live[k], op[k]) for k in idx.split(40, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    with np.load(PRIOR) as f:
        b = dict(f)
    for data in (u, h, b):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    ready = t["alive"][:, :, 2].any(1)
    target = labels(t, u, h)

    with np.load(CLEAN) as f:
        clean = dict(f)
    np.testing.assert_array_equal(clean["e"], t["e"])
    for s in (*SPLITS, "clean"):
        if s == "clean":
            split = clean["tr"], clean["te"]
            prior = tensor(clean["prior"])
        else:
            tr, te = folds(d, t["r"], s)
            split = tr & ready, te
            prior = tensor(b[s])
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = inputs(t, u, b["info"], key)
            p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert p.shape == (len(ready), 1475) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            died = p[:, :1024] @ SETS
            assert not died[~t["alive"][:, :, 2]].any()
            cause = p[:, 1024:1144].reshape(-1, 10, 12)
            np.testing.assert_allclose(cause.sum(-1), died, atol=0.0008)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
