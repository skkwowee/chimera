"""Tupelo. Forecast the response to an opposing gun injury.

Development spectator study on every Salal injury. Impact and +16
versions share end ticks. Primary compares body vs three center heights
at +16 for first teammate damage by name in ticks 33..128. Early always
counts as none in that score. Forecast three conditional time bins and
the shooter fate conditional on the first response bin. No damage by
any helper excludes a helper gun kill. Integrate the round across fates.
Each player also predicts first discharge vs being hit within 32 ticks,
then six shot, kill and survival endings by +128. Same-tick ties go to
firing. Direct predicts all joint times and slots with a single softmax
and the tactical and player outcomes in parallel without conditioning.
All folds use independent parameters. Fixed training duration.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from salalnet16 import FILE
from salalnet16 import inputs as base
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F
from tupelobank16 import BANK

STEPS, BATCH = 140, 48
MAIN = ("body", "center", "direct", "start", "pooled")
TEST = (
    "startcenter",
    "stationary",
    "reversepeer",
    "staleray",
    "noray",
    "nosound",
    "nostep",
    "nogun",
    "team",
    "wrong",
    "delay",
    "plain",
    "winner",
)


def path(s, key):
    return OUT / f"tupelonet-{s}-{key}-local.npz"


def targets(t, h, start=False):
    m = 0 if start else 1
    dt = m * 16
    fire, hurt, hit, kill = h["event"][:, m].transpose(2, 0, 1)
    dead = t["dt"] <= 128
    begins = np.minimum(fire, hurt)
    first = np.where(begins > dt + 32, 2, (hurt < fire).astype(int))
    finish = dead * 3 + np.select([kill <= 128, fire <= 128], [2, 1], default=0)
    far = (begins >= 80) & (fire <= 128) & (fire <= hurt)
    return np.stack([first, finish, far, t["alive"][:, :, 2 * m]], -1).astype(np.int64)


def block(a, center):
    line = a[..., 0]
    aim = a[..., 1]
    if center:
        line = line[..., ::3]
        aim = aim[..., ::3]
    ready = line * aim
    return np.stack([line.mean(-1), line.max(-1), line.min(-1), ready.max(-1), ready.mean(-1), aim.max(-1)], -1)


def inputs(t, h, key):
    start = key.startswith("start")
    g = 3 if start else 5
    dt = 0 if start else 16
    basekey = "start" if start else ("delay" if key == "delay" else "full")
    x, c, live, ok, y = base(t, basekey)
    n = len(t["r"])
    a = h["ray" + str(g)]
    v = block(a, key in ("center", "startcenter"))
    r = np.arange(n)[:, None]
    roles = t["roles"][:, :, :2].any(-1)
    eligible = t["alive"][:, :, g - 3] & ~roles
    j = np.arange(10)
    p = (j[:, None] // 5 == j // 5)[None] & eligible[:, None, :]
    peer = np.where(p, (j - j[:, None] - 1) % 5, 8).argmin(-1)
    peer = np.where(eligible, peer, j)
    if key == "stationary":
        v[:, :, 1:] = v[:, :, :1]
    if key == "reversepeer":
        v[:, :, 1:] = v[r, peer[:, :5], 1:]
    if key == "staleray":
        v = block(h["ray3"], False)
    if key == "noray":
        v.fill(0)
    if key in ("wrong", "team", "nogun", "nostep", "nosound"):
        signal = t["signal"][:, :, g - 3 : g + 1].copy()
        if key == "wrong":
            signal[..., 4:] = signal[r, peer, ..., 4:]
        if key == "team":
            active = t["alive"][:, :, g - 3]
            team = (j[:, None] // 5 == j // 5)[None] & active[:, None, :]
            signal[..., 4:] = (signal[:, None, ..., 4:] * team[..., None, None]).max(2)
        if key in ("nogun", "nosound"):
            signal[..., 5] = 0
        if key in ("nostep", "nosound"):
            signal[..., 4] = 0
        x[..., -24:] = tensor(signal.reshape(n, 10, 24))
    # Include both directions from each wounded-side actor to the shooter.
    # Shooter and other opponents use the common Salal geometry and team sums.
    ray = np.zeros((n, 10, 48), "f")
    ray[:, :5] = v.reshape(n, 5, -1)
    timebin = np.searchsorted([32, 79, 128], t["first"])
    arg = np.where(t["first"] > dt, t["name"], 5)
    truth = np.c_[arg, timebin, t["outcome"], t["won"], t["first"] <= dt]
    return torch.cat([x, tensor(ray)], -1), c, live, ok, tensor(truth), tensor(targets(t, h, start))


class Network(nn.Module):
    def __init__(self, n, dx, dc, key):
        super().__init__()
        self.key = key
        self.direct = key in ("direct", "winner")

        def param(i, j, scale=1.15):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        self.enc = param(dx, 64)
        self.bias = nn.Parameter(torch.zeros(n, 1, 64, device=DEVICE))
        self.msg = param(128 + dc, 48)
        self.own = param(64, 48)
        self.personal = param(48, 25, 0.25)
        self.com = param(128 + dc, 64)
        self.out = param(64, 20, 0.25)

    def forward(self, x, c, live, ok):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.enc + self.bias), 0.15, self.training) * live.reshape(n, m * 10, 1)
        pool = a.view(n, m, 2, 5, 64).sum(3).reshape(n, m, 128)
        v = torch.cat([pool, c], -1)
        msg = v if self.key == "pooled" else torch.cat([pool * 0, c], -1)
        actor = F.silu((a @ self.own).view(n, m, 10, 48) + (msg @ self.msg)[:, :, None])
        raw = (actor.flatten(1, 2) @ self.personal).view(n, m, 10, 25)
        score = (raw[:, :, :5, :3].transpose(2, 3) - 4).masked_fill(~ok[:, :, None], -1.0e5)
        z = F.silu(v @ self.com) @ self.out
        fate = z[..., :16].view(n, m, 4, 4)
        if not self.direct:
            fate = fate.clone()
            fate[:, :, 3, 2:] = -1.0e5
        return score, fate, z[..., 16:], raw[..., 3:6], raw[..., 6:24].view(n, m, 10, 3, 6), raw[..., 24]

    def loss(self, p, y, aux):
        score, fate, win, opening, finish, far = p
        player, phase, result, won, done = y.unbind(-1)
        turn, end, delay, active = aux.unbind(-1)

        def ce(x, j):
            return -x.log_softmax(-1).gather(-1, j[..., None]).squeeze(-1)

        def bce(x, j):
            return F.binary_cross_entropy_with_logits(x, j.float(), reduction="none")

        def pick(x, j):
            return x.gather(-2, j[..., None, None].expand(*j.shape, 1, x.shape[-1])).squeeze(-2)

        if self.direct:
            hit = ce(F.pad(score.flatten(-2), (0, 1)), torch.where(player < 5, phase * 5 + player, 15))
            who, order, action = phase * 0, result * 0, turn * 0
        else:
            clock = torch.arange(3, device=DEVICE)
            label = torch.where(phase[..., None] == clock, player[..., None], 5)
            hit = (ce(F.pad(score, (0, 1)), label) * (clock <= phase[..., None])).sum(-1)
            who, order, action = phase, result, turn
        loss = bce(win.gather(-1, order[..., None]).squeeze(-1), won)
        if self.key != "winner":
            loss = loss + hit + ce(pick(fate, who), result)
            if self.key != "plain":
                actor = ce(opening, turn) + ce(pick(finish, action), end) + bce(far, delay)
                loss = loss + 0.18 * (actor * active).sum(-1)
        return loss.mean(1).sum()

    def predict(self, p, known):
        score, fate, win, opening, finish, far = p
        action = opening.softmax(-1)
        if self.direct:
            joint = F.pad(score.flatten(-2), (0, 1)).softmax(-1)
            q = fate[:, :, 0].softmax(-1)
            value = win[..., :1].sigmoid()
            end = finish[..., 0, :].softmax(-1)
        else:
            h = F.pad(score, (0, 1)).softmax(-1)
            remain = h[..., 5].cumprod(-1)
            risk = F.pad(remain[..., :2], (1, 0), value=1)
            first = h[..., :5] * risk[..., None]
            joint = torch.cat([first.flatten(-2), remain[..., 2:]], -1)
            mass = torch.cat([first.sum(-1), remain[..., 2:]], -1)
            # Already observed helper hits use the earliest branch.
            branch = F.pad(known.float()[..., None], (0, 3))
            mass = mass * (1 - known.float()[..., None]) + branch
            q = (mass[..., None] * fate.softmax(-1)).sum(2)
            value = (win.sigmoid() * q).sum(-1, keepdim=True)
            end = (action[..., None] * finish.softmax(-1)).sum(-2)
        return torch.cat([joint, q, value, torch.cat([action, end, far.sigmoid()[..., None]], -1).flatten(-2)], -1)


def fit(x, c, live, ok, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    cm, cs = standard(c, w)
    model = Network(len(tr), x.shape[-1], c.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4), ((c[k] - cm) * cs).clamp(-4, 4), live[k], ok[k]
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), y[k][..., 4]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        h = dict(f)
    np.testing.assert_array_equal(h["e"], t["e"])
    d = development()[0]
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = inputs(t, h, key)
            p = torch.stack([fit(*args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 16), (16, 20)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2e-6)
            actor = p[:, 21:].reshape(-1, 10, 10)
            for a, b in ((0, 3), (3, 9)):
                np.testing.assert_allclose(actor[..., a:b].sum(-1), 1, atol=2e-6)
            assert not p[:, :15].reshape(-1, 3, 5).sum(1)[~args[3].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
