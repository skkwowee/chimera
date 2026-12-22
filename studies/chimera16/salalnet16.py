"""Salal. Fresh injury to teammate response, shooter fate and round.

Spectator only. Use the same episodes and +33..128 first helper hit
target at impact, +8 and +16. Keep the clock fixed for all controls at
+16. Stale freezes relative geometry and motion at impact but updates
the death and hit record, equipment, flash proxy and action signals.
Compare direct to elapsed-time hazards with shooter fate conditional
on first-hit timing and a round forecast conditional on shooter fate.
At inference integrate over predicted intermediates. No future states
enter the network. All training standardization and fits inside folds.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from salalbank16 import FILE, OFF
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

STEPS, BATCH = 135, 48
MAIN = ("full", "stale", "start", "eight", "direct")
TEST = ("still", "wrong", "team", "silent", "noshot", "nostep", "delay", "noview", "local", "old", "winner")


def path(s, key):
    return OUT / f"salalnet-{s}-{key}-local.npz"


def inputs(t, key):
    k = {"start": 3, "eight": 4}.get(key, 5)
    g = {"stale": 3, "old": 2}.get(key, k)
    dt = OFF[k]
    pose = t["pos"]
    live = t["live"]
    alive = t["alive"][:, :, k - 3]
    n = len(live)
    row = np.arange(n)
    slot = np.arange(10)
    b = row[:, None]
    threat = t["threat"]
    done = t["first"] <= dt
    ok = alive[:, :5] & t["ally"] & alive[row, threat, None] & ~done[:, None]
    early = np.where((t["first"] > dt) & (t["first"] <= 32), t["name"], 5)
    late = np.where((t["first"] > 32) & (t["first"] <= 128), t["name"], 5)
    for label in [early, late]:
        p = label < 5
        assert ok[row[p], label[p]].all()
    branch = np.select([t["first"] <= 32, late < 5], [0, 1], default=2)
    y = np.stack([early, late, branch, t["outcome"], t["won"], done, t["taken"] <= 128, t["lost"]], 1)
    z = pose[:, :, k]
    kit = np.concatenate(
        [t["roles"], alive[..., None], z[..., 5:9] / [100, 100, 5000, 30], z[..., 9:12], z[..., 14:15] > 0], -1
    )
    sig = t["signal"][:, :, k - 3 : k + 1].copy()
    if key == "delay":
        sig = t["signal"][:, :, :4].copy()
    if key == "noshot":
        sig[..., [0, 5]] = 0
    if key == "nostep":
        sig[..., [1, 4]] = 0
    if key == "silent":
        sig.fill(0)

    def view(a):
        m = t["geom"][:, a]
        x = pose[:, :, a]

        def pair(j):
            return np.concatenate([m[b, slot, j[:, None]], m[b, j[:, None], slot]], -1)

        alt = (
            (slot[:, None] // 5 != slot[None] // 5)[None]
            & (slot != threat[:, None, None])
            & (slot != t["hero"][:, None, None])
        )
        return np.concatenate(
            [
                pair(threat),
                pair(t["hero"])[..., :8],
                (m * alt[..., None]).max(2),
                (m.transpose(0, 2, 1, 3) * alt[..., None]).max(2),
                x[..., :3] / 2000,
            ],
            -1,
        )

    now = view(g)
    delta = now - view(g - 1)
    a = pose[:, :, g, :5] - pose[:, :, g - 1, :5]
    angle = np.deg2rad(a[..., 3:])
    motion = np.concatenate(
        [
            delta[..., :16],
            np.linalg.norm(a[..., :3], axis=-1, keepdims=True) / 32,
            a[..., :3] / 32,
            np.sin(angle),
            np.cos(angle),
        ],
        -1,
    )
    if key == "still":
        motion.fill(0)
    if key == "noview":
        now[..., :40] = 0
        motion[..., :16] = 0
    if key in ("wrong", "team"):
        idx = (slot[None, :, None] // 5 == slot // 5) & live[:, None, :] & ~t["roles"][:, None, :, :2].any(-1)
        who = np.where(idx, (slot - slot[:, None] - 1) % 5, 9).argmin(-1)
        swap = idx.any(-1) & ~t["roles"][:, :, :2].any(-1)
        if key == "wrong":
            motion = np.where(swap[..., None], motion[b, who], motion)
            sig = np.where(swap[..., None, None], sig[b, who], sig)
        else:
            sig = np.where(swap[..., None, None], (sig[:, None] * idx[..., None, None]).max(2), sig)
    x = np.concatenate([kit, now, motion, sig.reshape(n, 10, -1)], -1).astype("f")
    ctx = np.c_[
        t["context"], done, alive[:, :5].sum(1) / 5, alive[:, 5:].sum(1) / 5, alive[row, threat], alive[row, t["hero"]]
    ]
    return tensor(x), tensor(ctx.astype("f")), tensor(live), tensor(ok), tensor(y)


class Player(nn.Module):
    def __init__(self, n, dx, dc, key):
        super().__init__()
        self.key = key

        def param(i, j, scale=1.2):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        self.enc = param(dx, 48)
        self.bias = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))
        self.msg = param(96 + dc, 48)
        self.own = param(48, 48)
        self.hit = param(48, 2, 0.2)
        self.com = param(96 + dc, 48)
        self.out = param(48, 18, 0.2)

    def forward(self, x, c, live, ok):
        n, m = x.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.enc + self.bias), 0.17, self.training) * live.reshape(n, m * 10, 1)
        pool = a.view(n, m, 2, 5, 48).sum(3).reshape(n, m, 96)
        v = torch.cat([pool, c], -1)
        msg = torch.cat([pool * 0, c], -1) if self.key == "local" else v
        h = F.silu((a @ self.own).view(n, m, 10, 48) + (msg @ self.msg)[:, :, None])
        raw = (h[:, :, :5].reshape(n, m * 5, 48) @ self.hit).view(n, m, 5, 2).transpose(2, 3) - 3.7
        logits = F.pad(raw.masked_fill(~ok[:, :, None], -1.0e5), (0, 1))
        z = F.silu(v @ self.com) @ self.out
        return logits, z[..., :12].view(n, m, 3, 4), z[..., 12:16], z[..., 16:]

    def loss(self, p, y):
        hit, fate, win, dead = p
        early, late, branch, outcome, won, done, taken, lost = y.unbind(-1)
        if self.key in ("direct", "winner"):
            branch = outcome * 0

        def ce(x, j):
            return -x.log_softmax(-1).gather(-1, j[..., None]).squeeze(-1)

        def bce(x, j):
            return F.binary_cross_entropy_with_logits(x, j.float(), reduction="none")

        a = ce(hit[:, :, 0], early)
        b = ce(hit[:, :, 1], late)
        if self.key != "direct":
            b = b * (early == 5)
        f = ce(fate.gather(2, branch[..., None, None].expand(-1, -1, 1, 4)).squeeze(2), outcome)
        w = win.gather(-1, (outcome if self.key not in ("direct", "winner") else branch)[..., None]).squeeze(-1)
        result = bce(w, won)
        if self.key != "winner":
            result = result + a + b + f + 0.5 * (bce(dead[..., 0], taken) + bce(dead[..., 1], lost))
        return result.mean(1).sum()

    def predict(self, p, y):
        hit, fate, win, dead = p
        early, late = hit.softmax(-1).unbind(2)
        known = y[..., 5:6].float()
        if self.key in ("direct", "winner"):
            q = fate[:, :, 0].softmax(-1)
            value = win[..., :1].sigmoid()
        else:
            part = early[..., 5:]
            mass = torch.cat(
                [1 - part * (1 - known), part * (1 - late[..., 5:]) * (1 - known), part * late[..., 5:] * (1 - known)],
                -1,
            )
            q = (mass[..., None] * fate.softmax(-1)).sum(2)
            value = (win.sigmoid() * q).sum(-1, keepdim=True)
            late = F.pad(part * late[..., :5], (0, 1)) + F.pad(1 - part * (1 - late[..., 5:]), (5, 0))
        return torch.cat([late, early, q, value, dead.sigmoid()], -1)


def fit(x, c, live, ok, y, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    cm, cs = standard(c, w)
    model = Player(len(tr), x.shape[-1], c.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4), ((c[k] - cm) * cs).clamp(-4, 4), live[k], ok[k]
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), y[k]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = dict(f)
    d = development()[0]
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = inputs(t, key)
            p = torch.stack([fit(*args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 6), (6, 12), (12, 16)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2e-6)
            assert not p[:, :5][~args[3].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
