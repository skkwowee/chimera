"""Send messages along each player's likely lines and response channels.

Compare estuaryarm mechanics with a second path for messages between
pairs. The original team pools and actors are retained. Each receiving
actor aggregates four weighted encodings from living senders. Keep
optimizer, sampling, seeds, architecture of all original layers and
losses fixed across all models. No auxiliary truth at inference.

With --paths fit a coherent sequence of conditional probabilities.
Chain resolves death before tick 32, subsequent death, a gun kill
conditioned on survival and a trade conditioned on a kill and survival.
Given predicts any death first and then its timing. Swap cycles only
the final cue channel among living teammates. Pure drops the win term
and serves only as a player model. The same conditional likelihood
covers every allowed personal trajectory. Report marginal probabilities
at the original clocks, summing over the unobserved future. This does
not force consistency between different players' outcomes.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuaryarm16 import features
from estuarynet16 import BATCH, DEVICE, POINTS, SEEDS, SPLITS, Actor, data, tensor
from estuarynet16 import file as old_file
from estuaryscore16 import report
from fordedge16 import MODELS, graph
from history16 import OUT
from torch import nn
from torch.nn import functional as F

PATHS = ("chain", "given", "swap", "pure")


def condition(y, key):
    death, frag, trade, late, clean, exchange = y.unbind(-1)
    early = death - late
    one = torch.ones_like(death)
    use = key == "given"
    target = torch.stack([death if use else early, late, frag, frag, trade, trade], dim=-1)
    mask = torch.stack([one, death if use else one - early, 1 - death, death, clean, exchange], dim=-1)
    return target, mask


def forecast(p, key):
    if key not in PATHS:
        return p
    a, b, c, d, e, f = p.unbind(-1)
    if key == "given":
        death = a
        late = a * b
    else:
        late = (1 - a) * b
        death = a + late
    clean = (1 - death) * c
    both = death * d
    return torch.stack([death, clean + both, clean * e + both * f, late, clean, both], dim=-1)


class Messenger(Actor):
    def __init__(self, n, width):
        super().__init__(n, width)
        self.route = nn.Parameter(torch.randn(n, 96, 16, device=DEVICE) * 0.085)

    def forward(self, x, live, offset, edge):
        n, m = live.shape[:2]
        h = F.silu(x.reshape(n, m * 10, -1) @ self.a + self.bias)
        h = F.dropout(h, p=0.18, training=self.training)
        h = F.silu(h @ self.b) * live.reshape(n, m * 10, 1)
        team = h.view(n, m, 2, 5, 24).sum(3).view(n, m * 2, 24)
        msg = (team @ self.c).view(n, m, 2, 16) + (team @ self.e).view(n, m, 2, 16).flip(2)
        v = ((h @ self.local).view(n, m, 2, 5, 16) + 0.4 * msg.unsqueeze(3)).view(n, m * 10, 16)
        # n folds, m episodes, 4 routes, 10 receivers, 24 sender coordinates.
        directed = edge.view(n * m, 40, 10) @ h.view(n * m, 10, 24)
        path = directed.view(n * m, 4, 10, 24).transpose(1, 2).reshape(n, m * 10, 96)
        v = v + (path @ self.route)
        raw = (F.silu(v) @ self.head).view(n, m, 10, 8) + self.prior
        slot = raw[:, :, :, 0] * live * self.sign
        return offset + slot.sum(-1), raw[:, :, :, 1:7], slot


def one(pack, edge, seed, key):
    train, test, x, live, win, label, offset, mu, norm = pack
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = len(train)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(POINTS), BATCH)) for a in train]))
    m = test.sum(1).max()
    valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in test]))
    fold = tensor(np.arange(n))[:, None]
    net = Messenger(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.07, fused=True)
    weights0 = tensor([1.0, 1.0, 1.8, 1.0, 1.0, 1.3])
    paths = key in PATHS
    if paths:
        label, mask = condition(label, key)
        net.prior.copy_(
            tensor(
                [0.0, -1.9 if key == "given" else -3.0, 0.5 if key == "given" else -2.5, -2.0, -2.0, -1.0, -1.0, 0.0]
            )
        )

    def batch(idx):
        v = ((x[idx] - mu) * norm).clamp(-5, 5)
        return net(v, live[idx], offset[fold, idx], edge[idx])

    results = {}
    loc = tensor(np.arange(m))[None, :] < tensor(test.sum(1))[:, None]
    back = np.argsort(np.where(test)[1])
    for step in range(1, max(POINTS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        logits, actor, delta = batch(idx)
        loss = F.binary_cross_entropy_with_logits(logits, win[idx], reduction="none")
        aux = F.binary_cross_entropy_with_logits(actor, label[idx], reduction="none")
        if key == "pure":
            loss = loss * 0
        factor = mask[idx] if paths else weights0
        aux = (aux * factor * live[idx].unsqueeze(-1)).sum((2, 3)) / live[idx].sum(-1).clamp(min=1)
        reg = 0.12 * delta.square().sum(-1)
        total = (loss + reg + aux).mean(1).sum()
        total.backward()
        opt.step()
        if step in POINTS:
            net.eval()
            with torch.no_grad():
                w, a, c = batch(valid)
                assert torch.isfinite(w).all() and torch.isfinite(a).all()
                results[step] = tuple(t[loc].cpu().numpy()[back] for t in (w.sigmoid(), forecast(a.sigmoid(), key), c))
            net.train()
    return results


def file(split, key):
    if key == "mechanics":
        return old_file(split, key)
    if key in PATHS:
        return OUT / f"fordpath-{split}-{key}-local.npz"
    return OUT / f"fordnet-{split}-{key}-local.npz"


def train(z, split, key):
    start = time.monotonic()
    pack = data(z, key, split)
    use = pack[1].any(0)
    if key == "swap":
        mix = z["press"].copy()
        mix[:, 3] = graph(z, "wrong")[:, 3]
        edge = tensor(mix)
    else:
        edge = tensor(graph(z, "press" if key in PATHS else key))
    runs = [one(pack, edge, s, key) for s in SEEDS]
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
    fixed, dyn, _ = features(z)
    extra = np.concatenate([fixed, dyn], axis=-1).astype("f") * z["live"][:, :, None]
    z["trade"] = np.concatenate([z["trade"], extra], axis=-1)
    with np.load(OUT / "fordedge-local.npz") as f:
        for col in ["r", "tick"]:
            np.testing.assert_array_equal(z[col], f[col])
        z.update(press=f["press"], reverse=f["reverse"])
    for split in splits:
        for key in models:
            train(z, split, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MODELS + PATHS)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--paths", action="store_true")
    opt = parser.parse_args()
    keys = PATHS if opt.paths else MODELS
    if not opt.score:
        run([opt.split] if opt.split else SPLITS, [opt.model] if opt.model else keys)
    if not (opt.split or opt.model):
        refs = ("press", "mechanics") if opt.paths else ("mechanics",)
        report(file, (*keys, *refs), POINTS, "fordpath" if opt.paths else "fordnet")
