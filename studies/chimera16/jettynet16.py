"""Who fights, who fires first and who wins, given a five-second gun kill?

Refit on the unique first opposing gun kills in each training group.
Score all legal pairs in parallel. Sum directed utilities for the pair
ranking and difference the two utilities for kill direction. Dedicated
rank and duel fits isolate the objectives. The shared fit also predicts
which participant fired first, who inflicted first damage within that
pair and who won conditional on each hypothetical damage direction.
Marginalize that last forecast over the two predicted first hitters.
A shot may concern a different opponent. Demo features do not establish
perception. No future event or identity enters held inference.

Predict all four timing windows at every preplant pause with a fixed
time basis. A separate timing forecast supplies window probabilities.
In strict controls, plain drops auxiliary training, single drops row
and column communication, flat drops the timing slope, peer changes
weapon assignment, wrong changes cue assignment, quiet drops cues,
back reverses motion, and shuffled reallocates task times within each
training fold. Use development data only. Every independent model uses
its own training statistics. No test metric determines when to stop.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from havennet16 import design
from history16 import OUT
from islegrid16 import FILE, SPLITS
from reticleevent16 import data
from torch import nn
from torch.nn import functional as F
from triggergrid16 import EDGES

KEYS = ("joint", "rank", "duel")
CHECKS = ("plain", "single", "wrong", "back", "peer", "quiet", "flat", "shuffled")
BATCH = 40
STEPS = (40, 100, 220)
TIME = (1.0, 0.55, 0.0, -0.5)


def path(split, key):
    return OUT / f"jettynet-{split}-{key}-local.npz"


def read():
    with np.load(FILE) as f:
        z = dict(f)
    t = data()
    np.testing.assert_array_equal(z["r"], t["r"])
    use = z["pos"][:, 0] < 50
    assert t["known"][use].all()
    ix = np.flatnonzero(use)
    np.testing.assert_array_equal(t["lead"][ix], z["delay"][ix, 0])
    np.testing.assert_array_equal(t["kill"][ix], z["pos"][ix, 0] < 25)
    p = z["pos"][ix, 0]
    np.testing.assert_array_equal(t["pair"][ix], np.where(p < 25, p, 5 * (p % 5) + p // 5 - 5))
    y = np.eye(25, dtype="f")[t["pair"]] * use[:, None]
    assert not y[~z["valid"][:, :25]].any()
    z.update(
        y=y,
        truth=np.stack([t[k] for k in ["kill", "fire", "hit"]], 1).astype("f"),
        interval=np.searchsorted(EDGES, t["lead"], side="right"),
    )
    return z


def prepare(z, key, split):
    x = design(z, key)
    train = z[split + "_train"] & (z["pos"][:, 0] < 50)
    test = z[split + "_test"]
    assert not (train & test).any()
    tr = train.astype(float)
    live = z["valid"]
    count = (tr @ live.sum(1))[:, None]
    mu = (tr @ x.sum(1)) / count
    var = (tr @ (x * x).sum(1)) / count - mu**2
    timing = np.zeros(train.shape, "f")
    rng = np.random.default_rng(166)
    for u, a in enumerate(train):
        tt = np.asarray(TIME)[z["interval"][a]]
        if key == "shuffled":
            tt = rng.permutation(tt)
        timing[u, a] = tt
    moment = [tensor(a.astype("f")).view(len(tr), 1, 1, -1) for a in (mu, var.clip(min=0.2**2) ** -0.5)]
    return train, test, tensor(x), tensor(live), *moment, tensor(z["y"]), tensor(z["truth"]), tensor(timing)


class Duel(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def w(a, b, s=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (s / a**0.5))

        self.input = w(width, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.outgoing = w(32, 16, 0.35)
        self.incoming = w(32, 16, 0.35)
        self.own = w(32, 16)
        self.head = w(16, 16, 0.2)
        self.register_buffer("sign", tensor([1.0, -1.0, -1.0, -1.0, -1.0, 1.0]))

    def forward(self, x, live, slope):
        n, m = live.shape[:2]
        h = F.silu(x.reshape(n, m * 50, -1) @ self.input + self.bias)
        h = F.dropout(h, p=0.22, training=self.training) * live.reshape(n, m * 50, 1)
        v = h @ self.own
        if self.key != "single":
            adj = h.view(n, m * 2, 5, 5, 32)
            left = adj.sum(3).reshape(n, m * 10, 32) @ self.outgoing
            right = adj.sum(2).reshape(n, m * 10, 32) @ self.incoming
            w = left.view(n, m * 2, 5, 1, 16) + right.view(n, m * 2, 1, 5, 16)
            v = v + 0.5 * w.view(n, m * 50, 16)
        q = (F.silu(v) @ self.head).view(n, m, 2, 5, 5, 2, 8)[..., :6]
        both = q[:, :, 0] + self.sign * q[:, :, 1].transpose(2, 3)
        intercept, delta = both.reshape(n, m, 25, 2, 6).unbind(3)
        raw = intercept[:, :, None] + delta[:, :, None] * slope[..., None, None] * (self.key != "flat")
        return raw[..., 0].masked_fill(~live[:, :, None, :25], -1e4), raw[..., 1:]


def output(r, logit):
    kill, fire, hit, shift, common = logit.unbind(-1)
    edge = hit.sigmoid()
    strength = 2.5 + common
    up = (shift + strength).sigmoid()
    down = (shift - strength).sigmoid()
    return torch.stack([r.softmax(-1), kill.sigmoid(), fire.sigmoid(), edge, down + (up - down) * edge], -1)


def one(pack, seed, key):
    train, test, x, live, mu, scale, y, truth, timing = pack
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = len(train)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), size=(max(STEPS), BATCH)) for a in train]))
    row = torch.arange(n, device=DEVICE)[:, None]
    held = np.where(test)
    back = np.argsort(held[1])
    mx = test.sum(1).max()
    use = tensor(np.stack([np.resize(np.flatnonzero(b), mx) for b in test]))
    mask = torch.arange(mx, device=DEVICE)[None, :] < tensor(test.sum(1))[:, None]
    net = Duel(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True, weight_decay=0.12)
    times = tensor(list(TIME)).view(1, 1, 4)

    def apply(a, t):
        return net(((x[a] - mu) * scale).clamp(-5, 5), live[a], t)

    result = {}
    for k in range(1, max(STEPS) + 1):
        a = idx[:, k - 1]
        opt.zero_grad(set_to_none=True)
        pair, duel = apply(a, timing[row, a][:, :, None])
        label = y[a]
        rank = -(F.log_softmax(pair[:, :, 0], dim=2) * label).sum(2)
        chosen = (duel[:, :, 0] * label[:, :, :, None]).sum(2)
        true = truth[a]
        flags = true[:, :, -1]
        after = chosen[:, :, 3] + (2 * flags - 1) * (chosen[:, :, 4] + 2.5)
        aux = F.binary_cross_entropy_with_logits(after, true[:, :, 0], reduction="none") * (flags != 0.5)
        loss = F.binary_cross_entropy_with_logits(chosen[:, :, :3], true, reduction="none") * (true != 0.5)
        extra = 0.3 * loss[:, :, 1] + 0.45 * loss[:, :, 2] + 0.5 * aux
        total = (
            (key != "duel") * rank + (key != "rank") * loss[:, :, 0] + (key not in ("plain", "rank", "duel")) * extra
        )
        total.mean(1).sum().backward()
        opt.step()
        if k in STEPS:
            net.eval()
            with torch.no_grad():
                p = output(*apply(use, times))[mask].cpu().numpy()[back]
                result[k] = p if k == STEPS[-1] and key == "joint" else p[..., :2].copy()
            net.train()
    return result


def train(z, key, split):
    start = time.monotonic()
    pack = prepare(z, key, split)
    use = pack[1].any(0)
    runs = [one(pack, seed, key) for seed in SEEDS]
    out = dict(r=z["r"][use], tick=z["tick"][use])
    for step in STEPS:
        p = np.mean([b[step] for b in runs], 0)
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        np.testing.assert_allclose(p[:, :, :, 0].sum(2), 1, atol=1e-6)
        assert not (p[:, :, :, 0] * ~z["valid"][use, None, :25]).any()
        out["p" + str(step)] = p
    np.savez(path(split, key), **out)
    print(split, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=KEYS + CHECKS)
    parser.add_argument("--controls", action="store_true")
    opt = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [opt.split] if opt.split else SPLITS:
        keys = KEYS + CHECKS if split == "strict" else KEYS
        if opt.controls:
            keys = CHECKS if split == "strict" else ()
        for key in [opt.model] if opt.model else keys:
            train(z, key, split)


if __name__ == "__main__":
    main()
