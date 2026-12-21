"""Ten-slot CUDA study of trade, survival and round value at impact.

Each outer fold owns its own network. Batched matrix multiplication
runs independent parameter sets concurrently. One shared actor encoder
inside a network handles either team, with role flags, geometry, current
exposure and history of possible cues. A player communicates a latent
message to allies and opponents via two team sums. Signed contributions
correct training-only roster log odds. Predict death, gun kill, trade,
late death, kill and survive, kill and die alongside the round result.
No true intermediate labels are fed back at prediction time.

Direct drops auxiliary losses. Solo omits messages. Rotate replaces aim
in the current and projected blocks with a living teammate's, leaving
history and the rest of the state unchanged. Report all checkpoints as
development diagnostics. No held loss determines training length.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from history16 import OUT
from torch import nn
from torch.nn import functional as F

SPLITS = ("strict", "teams", "maps", "extra")
MODELS = ("joint", "direct", "solo", "rotate")
POINTS = (32, 96, 224)
SEEDS = (161, 162, 163)
BATCH = 128
TARGETS = ["death", "frag", "trade", "late", "clean", "exchange"]
DEVICE = "cuda"


def tensor(x):
    return torch.as_tensor(x, device=DEVICE)


class Actor(nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def w(i, j, scale=1):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        self.a = w(width, 48)
        self.b = w(48, 24)
        self.c = w(24, 16, 0.4)
        self.e = w(24, 16, 0.4)
        self.local = w(24, 16)
        self.head = w(16, 8, 0.12)
        self.bias = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))
        self.register_buffer("prior", tensor([0.0, -1.9, -2.0, -3.6, -2.7, -2.3, -3.7, 0.0]))
        self.register_buffer("sign", tensor([1.0] * 5 + [-1.0] * 5))

    def forward(self, x, live, offset, solo):
        n, m = live.shape[:2]
        h = F.silu(x.reshape(n, m * 10, -1) @ self.a + self.bias)
        h = F.dropout(h, p=0.18, training=self.training)
        h = F.silu(h @ self.b) * live.reshape(n, m * 10, 1)
        v = h @ self.local
        if not solo:
            team = h.view(n, m, 2, 5, 24).sum(3).view(n, m * 2, 24)
            msg = (team @ self.c).view(n, m, 2, 16) + (team @ self.e).view(n, m, 2, 16).flip(2)
            v = (v.view(n, m, 2, 5, 16) + 0.4 * msg.unsqueeze(3)).view(n, m * 10, 16)
        raw = (F.silu(v) @ self.head).view(n, m, 10, 8) + self.prior
        slot = raw[:, :, :, 0] * live * self.sign
        return offset + slot.sum(-1), raw[:, :, :, 1:7], slot


def data(z, key, split):
    train = z[split + "_train"]
    test = z[split + "_test"]
    live = z["live"]
    rot = key == "rotate"
    cols = ["base", "rotate" if rot else "pose", "turned" if rot else "advance", "action", "cover", "reaction", "trade"]
    x = np.concatenate([z[k] for k in cols], axis=2)
    x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[2] % 8)))
    assert np.isfinite(x).all() and not x[~live].any()
    n = train.shape[0]
    # Compute fold means from live training players. One row per
    # injury for labels and training sampling.
    counts = train.astype(float) @ live.sum(1)
    mu = (train.astype(float) @ x.sum(1)) / counts[:, None]
    var = (train.astype(float) @ np.square(x).sum(1)) / counts[:, None] - mu**2
    norm = var.clip(min=0.05**2) ** -0.5
    y = z["labels"][:, :, [0, 1, 2, 3, 7, 8]]
    return (
        train,
        test,
        tensor(x),
        tensor(live.astype("f")),
        tensor(z["win"]),
        tensor(y.astype("f")),
        tensor(z[split + "_offset"]),
        tensor(mu.astype("f")).view(n, 1, 1, -1),
        tensor(norm.astype("f")).view(n, 1, 1, -1),
    )


def one(pack, key, seed):
    train, test, x, live, win, label, offset, mu, norm = pack
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = len(train)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(POINTS), BATCH)) for a in train]))
    m = test.sum(1).max()
    valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in test]))
    fold = tensor(np.arange(n))[:, None]
    net = Actor(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.07, fused=True)
    weights0 = tensor([1.0, 1.0, 1.8, 1.0, 1.0, 1.3])

    def batch(idx):
        v = ((x[idx] - mu) * norm).clamp(-5, 5)
        return net(v, live[idx], offset[fold, idx], key == "solo")

    results = {}
    loc = tensor(np.arange(m))[None, :] < tensor(test.sum(1))[:, None]
    back = np.argsort(np.where(test)[1])
    for step in range(1, max(POINTS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        logits, actor, delta = batch(idx)
        loss = F.binary_cross_entropy_with_logits(logits, win[idx], reduction="none")
        aux = F.binary_cross_entropy_with_logits(actor, label[idx], reduction="none")
        aux = (aux * weights0 * live[idx].unsqueeze(-1)).sum((2, 3)) / live[idx].sum(-1).clamp(min=1)
        reg = 0.12 * delta.square().sum(-1)
        total = (loss + reg + (0.0 if key == "direct" else 1.0) * aux).mean(1).sum()
        total.backward()
        opt.step()
        if step in POINTS:
            net.eval()
            with torch.no_grad():
                w, a, c = batch(valid)
                assert torch.isfinite(w).all() and torch.isfinite(a).all()
                results[step] = tuple(t[loc].cpu().numpy()[back] for t in (w.sigmoid(), a.sigmoid(), c))
            net.train()
    return results


def file(split, key):
    return OUT / f"estuarynet-{split}-{key}-local.npz"


def train(z, split, key):
    start = time.monotonic()
    pack = data(z, key, split)
    use = pack[1].any(0)
    runs = [one(pack, key, s) for s in SEEDS]
    output = dict(r=z["r"][use], tick=z["tick"][use])
    for step in POINTS:
        for j, name in enumerate(("win", "player", "credit")):
            v = np.stack([r[step][j] for r in runs])
            output[name + str(step)] = v.mean(0)
            if not j:
                output["seeds" + str(step)] = v
    np.savez(file(split, key), **output)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


def run(splits, models):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    with np.load(OUT / "estuarybank-local.npz") as f:
        z = dict(f)
    for split in splits:
        for key in models:
            train(z, split, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MODELS)
    opt = parser.parse_args()
    run([opt.split] if opt.split else SPLITS, [opt.model] if opt.model else MODELS)
