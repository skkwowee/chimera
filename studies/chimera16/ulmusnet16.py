"""Ulmus. Forecast every subsequent casualty after a fresh gun injury.

Fixed primary is MSE of the mean of the eleven-state balance forecast
against Tupelo's linear projection. Use every development episode, pause
16 ticks after the initial damage. Score deaths between 17 and 128,
opponent losses minus losses for the injured side. Both sides can lose
players. Preserve zero loss for already closed episodes. No hidden split.

An edge represents a possible victim and an opponent. Predict which
opponent will shoot the victim dead, another cause or survival, which
opponents will damage this player early or later, and whether the player
fires first or takes gun damage first within half a second. Train an
explicit joint balance head from both teams and an independent correction
to the round win logit. Inference also integrates frozen conditional
win forecasts across possible balances. Offset models fitted separately
within each training fold. No held labels or preceding held forecasts
are used as features. Spectator information only.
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
from ulmusprior16 import PRIOR

MAIN = ("graph", "still", "count")
TEST = ("peer", "bare", "delay", "wrong", "team", "nosound", "nostep", "nogun", "nocue", "nogroup", "nooffset")
STEPS, BATCH = 132, 40


def path(s, key):
    return OUT / f"ulmusnet-{s}-{key}-local.npz"


def labels(t, u, h):
    actor = targets(t, h)
    killed = u["killer"]
    count = (killed < 6).reshape(len(killed), 2, 5).sum(2)
    y = np.c_[count[:, 1] - count[:, 0] + 5, t["won"], (t["outcome"] == 3) & (t["dead"] > 16)]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    return tensor(y), tensor(np.stack([killed, actor[..., 0]], -1)), tensor(pairs)


def inputs(t, u, info, key):
    live = t["alive"][:, :, 2]
    n = len(live)
    row = np.arange(n)[:, None]
    j = np.arange(10)
    team = (j[:, None] // 5 == j // 5)[None] & live[:, None, :]
    peer = np.where(team, (j - j[:, None] - 1) % 5, 9).argmin(-1)
    x = t["pos"][:, :, 5]
    dx = x[..., :5] - t["pos"][:, :, 3, :5]
    move = dx[..., :3] / 60
    angle = np.deg2rad(dx[..., 3:])
    sig = t["signal"][:, :, 2:6].copy()
    if key == "delay":
        sig = t["signal"][:, :, :4].copy()
    if key == "wrong":
        sig[..., 4:] = sig[row, peer, ..., 4:]
    if key == "team":
        sig[..., 4:] = (sig[:, None, ..., 4:] * team[..., None, None]).max(2)
    if key in ("nogun", "nosound"):
        sig[..., 5] = 0
    if key in ("nostep", "nosound"):
        sig[..., 4] = 0
    if key == "nocue":
        sig.fill(0)
    actor = np.concatenate(
        [
            t["roles"],
            x[..., 5:9] / [100, 100, 5000, 30],
            x[..., 9:12],
            x[..., 14:15] > 0,
            x[..., :3] / 2000,
            move,
            np.linalg.norm(move, axis=-1, keepdims=True),
            np.sin(angle),
            np.cos(angle),
            sig.reshape(n, 10, -1),
        ],
        -1,
    ).astype("f")
    ray = u["ray"].copy()
    if key == "still":
        ray[:, :, 1:] = ray[:, :, :1]
    if key == "peer":
        q = 5 * V + peer[:, K] % 5
        ray[:, :, 1:] = ray[row, q, 1:]
    current = t["geom"][:, 5, V, K]
    start = t["geom"][:, 3, V, K]
    past = u["past"] if key != "nocue" else u["past"] * 0
    single = np.concatenate([current, current - start, past, ray.reshape(n, 50, -1)], -1)
    edge = np.concatenate([single, single[:, REV]], -1)
    if key == "bare":
        edge.fill(0)
    # Context includes aggregate exposure and latest possible actions,
    # held fixed across player-input controls.
    z = np.c_[t["context"], info].astype("f")
    if key == "nogroup":
        z[:, 4:] = 0
    return tensor(actor), tensor(edge), tensor(z), tensor(live), tensor(live[:, V] & live[:, K])


class Exchange(nn.Module):
    def __init__(self, n, da, de, dz, key):
        super().__init__()
        self.key = key

        def w(i, j, s=1.1):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (s / i**0.5))

        self.person = w(da, 48)
        self.prior = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))
        self.pair = w(de, 24)
        self.sender = w(48, 24, 0.7)
        self.receiver = w(48, 24, 0.7)
        self.gate = w(24, 24)
        self.risk = w(24, 3, 0.2)
        self.merge = w(72, 32)
        self.turn = w(32, 4, 0.25)
        self.team = w(64, 48)
        self.match = w(dz, 48, 0.5)
        self.head = w(48, 13, 0.18)
        self.states = torch.arange(-5, 6, device=DEVICE)

    def forward(self, x, e, z, live, op, offset):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.person + self.prior), 0.16, self.training)
        victim = (a @ self.receiver).reshape(n, m, 2, 5, 1, 24)
        enemy = (a @ self.sender).reshape(n, m, 2, 5, 24).flip(2).unsqueeze(3)
        pair = (e.flatten(1, 2) @ self.pair).reshape(n, m, 2, 5, 5, 24)
        msg = F.silu(pair + victim + enemy).reshape(n, m * 50, 24)
        msg = F.dropout(msg, 0.14, self.training)
        h = F.silu(msg @ self.gate) + msg
        pairout = (h @ self.risk).view(n, m, 10, 5, 3)
        mask = op.view(n, m, 10, 5)
        shot = (pairout[..., 0] - 4.3).masked_fill(~mask, -1.0e5)
        damage = F.pad(pairout[..., 1:] - 3.8, (0, 1))
        group = h.view(n, m, 10, 5, 24).masked_fill(~mask[..., None], -1.0e4).amax(3)
        group = group * mask.any(-1, keepdim=True)
        p = F.silu(torch.cat([a, group.flatten(1, 2)], -1) @ self.merge) * live.view(n, m * 10, 1)
        unit = (p @ self.turn).view(n, m, 10, 4)
        ending = F.pad(torch.cat([shot, unit[..., :1] - 5.8], -1), (0, 1))
        open0 = unit[..., 1:]
        pooled = p.view(n, m, 2, 5, 32).sum(3).reshape(n, m, 64)
        t = F.dropout(F.silu(pooled @ self.team + z @ self.match), 0.25, self.training) @ self.head
        counts = live.view(n, m, 2, 5).sum(3)
        valid = (self.states >= -counts[..., 0:1]) & (self.states <= counts[..., 1:2])
        net = (t[..., :11] - 1.6 * self.states.abs()).masked_fill(~valid, -1.0e5)
        base = offset[..., 0] if self.key != "nooffset" else 0
        return net, t[..., 11] + base, t[..., 12] - 2.7, ending, open0, damage

    def loss(self, out, y, actor, hit, live, op):
        net, win, trade, end, turn, dmg = out

        def ce(x, k):
            return -x.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        def bce(x, k):
            return F.binary_cross_entropy_with_logits(x, k.float(), reduction="none")

        total = ce(net, y[..., 0]) + bce(win, y[..., 1]) + 0.5 * bce(trade, y[..., 2])
        if self.key != "count":
            players = ce(end, actor[..., 0]) + 0.45 * ce(turn, actor[..., 1])
            hp = ce(dmg.flatten(2, 3), hit)
            total = total + 0.5 * (players * live).sum(-1) + 0.28 * (hp * op).sum(-1)
        return total.mean(1).sum()

    def predict(self, out, offset, live, op):
        net, win, trade, end, turn, dmg = out
        mass = net.softmax(-1)
        integrated = (mass * offset[..., 2:].sigmoid()).sum(-1)
        win0 = torch.stack([win.sigmoid(), integrated, trade.sigmoid(), offset[..., 0].sigmoid(), offset[..., 1]], -1)
        roles = torch.cat([end.softmax(-1), turn.softmax(-1)], -1) * live[..., None]
        duel = dmg.softmax(-1)[..., :2].flatten(2, 3) * op[..., None]
        return torch.cat([mass, win0, roles.flatten(2), duel.flatten(2)], -1)


def fit(args, target, prior, split, key, seed):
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
    model = Exchange(n, x.shape[-1], e.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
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
    for s in SPLITS:
        tr, te = folds(d, t["r"], s)
        split = tr & ready, te
        prior = tensor(b[s])
        with np.load(OUT / f"tupelovalue-{s}-local.npz") as f:
            bench = f["direct"]
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = inputs(t, u, b["info"], key)
            p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(p[ready, 14], bench[ready], atol=2.0e-6)
            p[~ready, 11:13] = bench[~ready, None]
            p[~ready, 14] = bench[~ready]
            p[~ready, 13] = 0
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=2e-6)
            roles = p[:, 16:116].reshape(-1, 10, 10)
            for a, c in ((0, 7), (7, 10)):
                np.testing.assert_allclose(roles[..., a:c].sum(-1), t["alive"][:, :, 2], atol=2e-6)
            assert not p[:, 116:].reshape(-1, 50, 2)[~args[4].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
