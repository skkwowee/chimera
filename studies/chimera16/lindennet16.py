"""Learned attention over the last completed rounds in the current demo.

One shared encoder per fold attends to each anonymous player's six
prior windows using current movement and action context. Add the
retrieved features to that player's contribution before combining
both teams and the C4 holder. Train the engagement timing, second
kill, trade, survival, site and winner heads of Reed together.
No prior prediction trained on a held outcome enters this network.
The windows contain raw completed events. Controls keep all input
and hidden dimensions, minibatches, seeds and regularization fixed.

Blank suppresses all previous-round inputs. Team pools players within
each team. Wrong assigns the next slot in the same lineup. Side uses
the former side's slots even after a switch. Same discards opposite
side history. Skip excludes the most recent completed round. Result
drops exchange and winner fields. Activity drops historical cues and
movement. Fixed averages valid windows. Pure uses only the resolution
and winner loss. Development splits only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from cedarnet16 import create
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from lindengrid16 import FILE
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import Sequence, design
from torch import nn
from torch.nn import functional as F

MAIN = ("player", "blank", "team")
TEST = ("wrong", "side", "same", "skip", "result", "activity", "fixed", "pure", "pure_blank")


def path(s, k):
    return OUT / f"lindennet-{s}-{k}-local.npz"


def tokens(g, key):
    x = g[key if key in ("same", "side", "skip") else "player"].copy()
    if key in ("blank", "pure_blank"):
        x[:] = 0
    if key == "team":
        v = x.reshape(-1, 2, 5, 6, 40)
        v[:] = v.mean(2, keepdims=True)
    if key == "wrong":
        x = np.roll(x.reshape(-1, 2, 5, 6, 40), 1, axis=2).reshape(x.shape)
    if key == "result":
        x[:, :, :, 24:36] = 0
    if key == "activity":
        x[:, :, :, 12:24] = 0
    return x


class Memory(Sequence):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "joint")

        def weight(a, b, scale):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (scale / a**0.5))

        self.query = weight(48, 8, 0.5)
        self.memory = weight(40, 24, 0.8)
        self.update = weight(16, 24, 0.3)
        self.fixed = key == "fixed"

    def retrieve(self, v, i, z):
        n, b = i.shape
        records = z["history"][z["round_id"][i]]
        available = records[:, :, :, :, 36] > 0
        packed = (records.reshape(n, b * 60, 40) @ self.memory).reshape(n, b, 10, 6, 24)
        key, value = packed.split([8, 16], -1)
        query = (v @ self.query).reshape(n, b, 10, 1, 8)
        score = (key * query).sum(-1) * (0.0 if self.fixed else 0.35)
        prob = score.masked_fill(~available, -1e4).softmax(-1) * available
        # With no earlier round the attention returns an exact zero.
        history = (value * prob[..., None]).sum(3).reshape(n, b * 10, 16)
        return F.silu(history) @ self.update

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        v = F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b)
        v = F.dropout(v, p=0.14, training=self.training)
        a = F.silu(v @ self.act + self.retrieve(v, i, z)).reshape(n, b, 10, 24) * live[..., None]
        team = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([team * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        actor = (F.silu(u) @ self.local).reshape(n, b, 10, 8) + self.local0
        state = torch.cat([team, ctx], 2)
        g = F.dropout(F.silu(state @ self.core + self.c), p=0.20, training=self.training)
        out = g @ self.out + self.d
        left = z["left"][i]
        fight = out[:, :, :5] + self.fight0
        site = out[:, :, 5:12] + self.site0
        site = site.masked_fill((left <= 5)[..., None] & self.site_open, -1e4)
        site = site[:, :, None, :] + self.fs[:, None]
        direct = out[:, :, 12:18] + self.value0
        tail = out[:, :, 18:24] + self.value0
        block = (left <= 15)[..., None] & self.play
        direct = direct.masked_fill(block, -1e4)
        tail = tail.masked_fill(block, -1e4)
        if not self.coarse:
            detail = F.pad(out[:, :, 24:], (0, 1))[:, :, self.index]
            fight = (fight[:, :, self.group] + detail + self.prior).masked_fill(~z["possible"][i], -1e4)
            site = site[:, :, self.group]
            if self.full:
                site = site + self.branch_site[:, None]
        return actor, fight, site, direct, tail


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Memory(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.train_loss(z, y, i, row, col, key.startswith("pure"))
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {
            k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy()
            for k in parts[0]
            if not key.startswith("pure") or k == "direct"
        }


def run(z, a, c, g, s, key):
    start = time.monotonic()
    base = np.concatenate([z["base"], c["main"]], 2)
    prep = setup(design(dict(z, base=base), a, "joint"), "joint", s)
    prep[2].update(possible=tensor(a["possible"]), history=tensor(tokens(g, key)), round_id=tensor(g["idx"]))
    prep[3].update(fight=tensor(z["code"]))
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k != "actor":
            np.testing.assert_allclose(v.sum((1, 2) if k == "chain" else -1), 1, atol=1e-6)
    if not key.startswith("pure"):
        np.testing.assert_allclose(out["chain"].sum(2), out["site"], atol=1e-6)
        assert not out["actor"][~z["live"][use]].any()
        assert not out["fight"][~a["possible"][use]].any()
    np.savez(path(s, key), r=z["r"][use], **out)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a, c = create()
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, a, c, g, s, key)
