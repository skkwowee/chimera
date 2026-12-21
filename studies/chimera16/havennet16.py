"""Conditional hazards over all legal directed firefights. Development only.

Three-seed GPU refits with disjoint fold parameters and train-only
scaling. A network shared by every directed pair reads their posture,
projected lines, timing, recent activity and site access. The second
layer pools other contests involving the same shooter and the same
victim. The first pair of damage logits and first pair of gun-kill
logits use two successive time bins with a no-event alternative. Learn
which side follows the first kill, conditional on its time bin and
players. The held joint forecast sums over every possible first kill.
Ties go to the outside alternative as in havengrid. No auxiliary
truth at inference. The competing hit and kill heads are separate.

Single drops the message sums, peer reassigns weapon clocks and items,
wrong cycles extra cue features, back reverses motion probes and quiet
removes only the extra cue block. Baseline emissions remain throughout.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from havengrid16 import FILE, SPLITS
from history16 import OUT
from torch import nn
from torch.nn import functional as F

KEYS = ("linked", "single", "peer", "wrong", "back", "quiet")
POINTS = (40, 100, 200)
BATCH = 64


def read():
    with np.load(FILE) as f:
        return dict(f)


def path(split, key):
    return OUT / f"havennet-{split}-{key}-local.npz"


def design(z, key):
    cue = z["wrong"] if key == "wrong" else z["cue"] * (key != "quiet")
    x = np.concatenate(
        [
            z["base"],
            z["back" if key == "back" else "front"],
            z["swing"],
            z["peer" if key == "peer" else "weapon"],
            cue,
            z["site"],
        ],
        axis=2,
    )
    x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[2] % 8)))
    assert not x[~z["valid"]].any() and np.isfinite(x).all()
    return x


def outcomes(z):
    n = len(z["r"])
    y = np.zeros((n, 2, 2, 51), "f")
    y[:, :, :, 50] = 1.0
    delay = z["delay"]
    for task in [0, 1]:
        rows = np.flatnonzero(z["pos"][:, task] < 50)
        slot = z["pos"][rows, task]
        when = (delay[rows, task] >= 64).astype(int)
        y[rows, task, when, slot] = 1.0
        y[rows, task, when, 50] = 0.0
        y[rows[when == 0], task, 1] = 0.0
    link = y[:, 0, :, :50, None] * np.eye(4, dtype="f")[z["reply"]][:, None, None, :]
    return tensor(y), tensor(link)


def pack(z, key, split):
    x = design(z, key)
    tr, te = z[split + "_train"], z[split + "_test"]
    n = len(tr)
    total = (tr.astype(float) @ z["valid"].sum(1))[:, None]
    mu = (tr.astype(float) @ x.sum(1)) / total
    var = (tr.astype(float) @ (x * x).sum(1)) / total - mu**2
    scale = var.clip(min=0.15**2) ** -0.5
    moment = [tensor(v.astype("f")).view(n, 1, 1, -1) for v in (mu, scale)]
    return tr, te, tensor(x), tensor(z["valid"]), *moment, *outcomes(z)


class Race(nn.Module):
    def __init__(self, n, width, interact):
        super().__init__()
        self.interact = interact

        def w(i, j, s=1):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (s / i**0.5))

        self.enc = w(width, 32)
        self.local = w(32, 16)
        self.left = w(32, 16, 0.35)
        self.right = w(32, 16, 0.35)
        self.head = w(16, 16, 0.16)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.register_buffer("prior", tensor([-4.6, -4.0, -4.2, -4.3, 0.0, -1.0, -1.5, -2.0, 0.0, -1.7, -2.0, -2.5]))

    def forward(self, x, valid):
        n, m = valid.shape[:2]
        h = F.silu(x.view(n, m * 50, -1) @ self.enc + self.bias)
        h = F.dropout(h, p=0.16, training=self.training) * valid.reshape(n, m * 50, 1)
        v = h @ self.local
        if self.interact:
            e = h.view(n, m * 2, 5, 5, 32)
            a = e.sum(3).view(n, m * 10, 32) @ self.left
            b = e.sum(2).view(n, m * 10, 32) @ self.right
            v = (v.view(n, m * 2, 5, 5, 16) + 0.5 * (a.view(n, m * 2, 5, 1, 16) + b.view(n, m * 2, 1, 5, 16))).view(
                n, m * 50, 16
            )
        raw = (F.silu(v) @ self.head).view(n, m, 50, 16)[..., :12] + self.prior
        first = raw[..., :4].masked_fill(~valid[:, :, :, None], -1e4)
        first = F.pad(first.transpose(2, 3).reshape(n, m, 2, 2, 50), (0, 1))
        return first, raw[..., 4:].reshape(n, m, 50, 2, 4).transpose(2, 3)


def predict(hazard, reply):
    h = hazard.softmax(-1)
    q = torch.stack([h[:, :, :, 0, :50], h[:, :, :, 1, :50] * h[:, :, :, 0, 50:]], dim=3)
    joint = q[:, :, 0, :, :, None] * reply.softmax(-1)
    return q, joint


def one(data, key, seed):
    train, test, x, active, mu, scale, y, link = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(train)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(POINTS), BATCH)) for a in train]))
    m = test.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in test]))
    loc = tensor(np.arange(m))[None, :] < tensor(test.sum(1))[:, None]
    back = np.argsort(np.where(test)[1])
    net = Race(n, x.shape[-1], key != "single")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.08, fused=True)
    weight = tensor([1.0, 0.6])

    def batch(idx):
        return net(((x[idx] - mu) * scale).clamp(-5, 5), active[idx])

    results = {}
    for step in range(1, max(POINTS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        a, b = batch(idx)
        main = (F.log_softmax(a, dim=-1) * y[idx]).sum((-1, -2))
        aux = (F.log_softmax(b, dim=-1) * link[idx]).sum((-1, -2, -3))
        loss = -((main * weight).sum(-1) + 0.65 * aux).mean(1).sum()
        loss.backward()
        opt.step()
        if step in POINTS:
            net.eval()
            with torch.no_grad():
                q, j = predict(*batch(held))
                results[step] = tuple(v[loc].cpu().numpy()[back] for v in (q, j))
            net.train()
    return results


def train(z, key, split):
    start = time.monotonic()
    data = pack(z, key, split)
    use = data[1].any(0)
    runs = [one(data, key, s) for s in SEEDS]
    out = {"r": z["r"][use], "tick": z["tick"][use]}
    for step in POINTS:
        p, j = [np.stack([run[step][k] for run in runs]).mean(0) for k in range(2)]
        assert np.isfinite(p).all() and p.min() >= 0 and p.sum((2, 3)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None, None, :]).any()
        np.testing.assert_allclose(p[:, 0], j.sum(-1), atol=1e-6)
        out["q" + str(step)] = p
        out["joint" + str(step)] = j.reshape(len(j), 2, 2, 25, 4).sum(3).reshape(len(j), 4, 4)
        if step == POINTS[-1]:
            out["detail"] = j
    np.savez(path(split, key), **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=KEYS)
    opt = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [opt.split] if opt.split else SPLITS:
        for key in [opt.model] if opt.model else KEYS:
            train(z, key, split)


if __name__ == "__main__":
    main()
