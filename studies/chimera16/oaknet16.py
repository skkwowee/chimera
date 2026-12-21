"""Ten-player GPU forecasts of pressure and the conditional round outcome.

A set encoder shares weights across players. Aggregate by side, preserving
the C4 holder separately. Forecast five opening fight states, then seven
states of site and round progress conditional on each fight, all at +5s.
The order is probabilistic, not a claim about which event happened first.
For every joint state estimate which 15-second outcome and round winner
will occur. Sum over all 35 states for the forecast. No held future enters
the forward pass. Train with direct and conditional losses side by side.

Pure fits only the direct head. Solo removes player-specific context from
the player heads. No_move and quiet suppress the respective extra blocks.
Swap and wrong cycle cue history and movement separately among survivors
on each team. Lag and back substitute periods ending a second earlier.
Summary context and static geometry stay in every fit. Strict, maps,
teams and extra are development refits. No validation observations.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from keelnet16 import scheme
from oakgrid16 import FILE_OUT, SPLITS
from torch import nn
from torch.nn import functional as F

MAIN = ("joint", "pure", "round")
TEST = ("solo", "no_move", "quiet", "swap", "wrong", "lag", "back", "clock")
SIZE = 64
STEPS = 220


def path(split, key):
    return OUT / f"oaknet-{split}-{key}-local.npz"


def read():
    with np.load(FILE_OUT) as f:
        return dict(f)


def setup(z, key, split):
    tr, te = z[split + "_train"], z[split + "_test"]
    live = z["live"]
    m = z[key if key in ("wrong", "back") else "move"] * (key != "no_move")
    a = z[{"swap": "other", "lag": "stale"}.get(key, "action")] * (key != "quiet")
    x = np.concatenate([z["base"], z["crowd"], m, a], 2)
    x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[2] % 8)))
    ctx = z["context"]
    assert not x[~live].any()

    def stats(q, mask):
        f = tr.astype(float)
        denom = (f @ mask.sum(1))[:, None]
        mu = (f @ q.sum(1)) / denom
        scale = ((f @ (q * q).sum(1)) / denom - mu**2).clip(min=0.08**2) ** -0.5
        return [tensor(k.astype("f"))[:, None] for k in (mu, scale)]

    mean, scale = stats(x, live)
    mu, std = stats(ctx[:, None], np.ones((len(x), 1)))
    weights = scheme(z["group"], tr, te, key if key in ("round", "clock") else "root")
    data = dict(
        x=tensor(x),
        live=tensor(live.astype("f")),
        carry=tensor(z["carrier"].astype("f")),
        ctx=tensor(ctx),
        mean=mean[:, :, None],
        scale=scale[:, :, None],
        mu=mu,
        std=std,
        weights=tensor(weights),
        left=tensor(z["left"]),
    )
    labels = dict(
        fight=tensor(z["fight"]),
        site=tensor(z["site"]),
        target=tensor(z["target"]),
        known=tensor(z["known"]),
        aux=tensor(z["aux"].astype("f")),
    )
    return tr, te, data, labels


class Race(nn.Module):
    def __init__(self, n, w, ctx, key):
        super().__init__()

        def param(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        def bias(a):
            return nn.Parameter(torch.zeros(n, 1, a, device=DEVICE))

        self.enc = param(w, 48)
        self.b = bias(48)
        self.act = param(48, 24)
        self.msg = param(72, 16)
        self.aux = param(24, 16)
        self.local = param(16, 8, 0.3)
        self.core = param(ctx + 72, 64)
        self.c = bias(64)
        self.out = param(64, 48, 0.2)
        self.d = bias(48)
        self.solo = key == "solo"
        self.fs = nn.Parameter(torch.zeros(n, 5, 7, device=DEVICE))
        self.fy = nn.Parameter(torch.zeros(n, 5, 6, device=DEVICE))
        self.sy = nn.Parameter(torch.zeros(n, 7, 6, device=DEVICE))
        self.register_buffer("local0", tensor([-2.0, -3.0, -3.4, -5.6]))
        self.register_buffer("fight0", tensor([0.0, -2.1, -2.0, -4.0, -3.3]))
        self.register_buffer("site0", tensor([0.0, -2.6, -4.0, -2.3, -3.1, -3.2, -5.0]))
        self.register_buffer("value0", tensor([0.0, -0.35, -2.9, -1.8, -1.6, -3.0]))
        self.register_buffer(
            "allowed",
            tensor(
                np.array(
                    [[True] * 6] * 4
                    + [[False, False, True, True, False, False], [False] * 4 + [True, False], [False] * 5 + [True]]
                )
            ),
        )
        self.register_buffer("site_open", tensor(np.arange(7) < 4))
        self.register_buffer("play", tensor(np.arange(6) < 2))

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        v = F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b)
        v = F.dropout(v, p=0.14, training=self.training)
        a = F.silu(v @ self.act).reshape(n, b, 10, 24) * live[..., None]
        team = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([team * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        actor = (F.silu(u) @ self.local).reshape(n, b, 10, 8)[..., :4] + self.local0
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
        return actor, fight, site, direct, tail

    def train_loss(self, z, y, i, row, col, pure):
        a, f, s, d, v = self(z, i)

        def ce(raw, target):
            return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

        target = y["target"][i]
        main = ce(d, target)
        if not pure:
            seen = y["known"][i]
            j, k = y["fight"][i], y["site"][i]
            nxt = (v + self.fy[row, j] + self.sy[row, k]).masked_fill(~self.allowed[k], -1e4)
            follow = ce(s[row, col, j], k) + ce(nxt, target)
            personal = F.binary_cross_entropy_with_logits(a, y["aux"][i], reduction="none")
            aux = (personal.sum(3) * z["live"][i]).sum(2)
            main = main + ce(f, j) * 0.55 + seen * (follow + 0.20 * aux)
        return (main * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        a, f, s, d, v = self(z, i)
        cond = (v[:, :, None, None] + self.fy[:, None, :, None] + self.sy[:, None, None]).masked_fill(
            ~self.allowed, -1e4
        )
        q = f.softmax(-1)
        joint = q[..., None] * s.softmax(-1)
        chain = (joint[..., None] * cond.softmax(-1)).sum(2)
        return dict(
            actor=a.sigmoid() * z["live"][i, ..., None],
            cross=joint,
            direct=d.softmax(-1),
            chain=chain,
            byfight=(s.softmax(-1)[..., None] * cond.softmax(-1)).sum(3),
        )


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Race(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.train_loss(z, y, i, row, col, key == "pure")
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
            if key != "pure" or k == "direct"
        }


def run(z, split, key):
    start = time.monotonic()
    prep = setup(z, key, split)
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k != "actor":
            np.testing.assert_allclose(v.sum(-1) if k == "byfight" else v.reshape(len(v), -1).sum(1), 1.0, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["chain"].sum(2), out["cross"].sum(1), atol=1e-6)
        assert not out["actor"][~z["live"][mask]].any()
    np.savez(path(split, key), r=z["r"][mask], **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--model", choices=MAIN + TEST)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(z, split, key)
