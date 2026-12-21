"""Predict the distribution of remaining preplant pauses by eventual winner.

Each fold learns two categorical laws for how many eligible pauses
remain in a round after this one. Use the observed winner in training
only. At inference the network emits both distributions. A pause
cannot occur later than the scheduled 110-second cutoff. Elapsed
pause count is computed as a prefix and missing observations are
allowed. No realized length or winner enters held predictions.

The expected reciprocal total count in each scenario gives a change
of sampling measure from uniform pauses toward uniform rounds. This
addresses the evaluation target. It is not evidence a play helped.
Use development only. Save per-fold predictions locally.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from jettyearly16 import drivers
from torch import nn
from torch.nn import functional as F

STEPS = (50, 150, 300)
KEYS = ("roster", "all", "action")


def path(split, key):
    return OUT / f"jettyclock-{split}-{key}-local.npz"


def labels(frame):
    groups = frame.groupby(["series", "demo", "round"])
    elapsed = groups.cumcount().to_numpy() + 1
    size = groups.series.transform("size").to_numpy()
    second = frame.seconds.to_numpy()
    left = ((110 - second) // 5).astype(int)
    assert (groups.seconds.diff().fillna(5) >= 5).all()
    assert (size - elapsed <= left).all() and left.max() == 20
    return elapsed, left, size - elapsed


def features(d):
    r, y, banks = drivers(d)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        state = f["base"]
        front = f["front"]
        cue = f["cue"]
        valid = f["valid"]
    ready = state[:, :, 16]
    x = state[:, :, 2] * ready
    aim = (state[:, :, 0] + state[:, :, 9] + front[:, :, :2].max(2)) * x

    def pool(p):
        v = (p * valid).reshape(len(r), 2, 25)
        return np.c_[v.max(2), v.sum(2)]

    extra = np.c_[
        pool(aim),
        pool(aim * cue[:, :, 13]),
        pool(aim * cue[:, :, 15]),
        pool(aim * cue[:, :, 17]),
        pool(state[:, :, 24]),
        pool(x * state[:, :, 15]),
        pool(state[:, :, 18]),
        pool(state[:, :, 20]),
    ]
    banks["action"] = np.c_[banks["all"], extra]
    return r, y.astype(int), banks


class Length(nn.Module):
    def __init__(self, n, width):
        super().__init__()
        self.fc = nn.Parameter(torch.randn(n, width, 32, device=DEVICE) / width**0.5)
        self.head = nn.Parameter(torch.randn(n, 32, 48, device=DEVICE) * 0.025)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.end = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))

    def forward(self, x, valid):
        h = F.dropout(F.silu(x @ self.fc + self.bias), p=0.2, training=self.training)
        q = (h @ self.head + self.end)[..., :42].view(*x.shape[:2], 2, 21)
        return q.masked_fill(~valid[:, :, None, :], -1e4)


def train(x, train, test, labels, left, seed):
    n = len(train)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = train / train.sum(1, keepdims=True)
    mu = w @ x
    scale = (w @ (x * x) - mu**2).clip(0.1**2) ** -0.5
    mu, scale = [tensor(a.astype("f"))[:, None] for a in (mu, scale)]
    inp = tensor(x.astype("f"))
    possible = tensor(left[:, None] >= np.arange(21))
    truth = tensor(labels)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(STEPS), 128)) for a in train]))
    m = test.sum(1).max()
    order = np.argsort(np.where(test)[1])
    gather = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in test]))
    keep = tensor(np.arange(m)[None] < test.sum(1)[:, None])
    net = Length(n, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.15, fused=True)

    def batch(i):
        return net(((inp[i] - mu) * scale).clamp(-5, 5), possible[i])

    result = {}
    for step in range(1, max(STEPS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        loss = -(truth[idx] * F.log_softmax(batch(idx), dim=-1)).sum((2, 3)).mean(1).sum()
        loss.backward()
        opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                result[step] = batch(gather).softmax(-1)[keep].cpu().numpy()[order]
            net.train()
    return result


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    d = development()[0]
    r, y, banks = features(d)
    elapsed, left, extra = labels(d.iloc[r])
    truth = np.eye(42, dtype="f")[21 * y + extra].reshape(-1, 2, 21)
    for split in SPLITS:
        with np.load(FILE) as f:
            tr, te = f[split + "_train"], f[split + "_test"]
        use = te.any(0)
        series = d.series.to_numpy()[r]
        for a, b in zip(tr, te, strict=True):
            assert not set(series[a]) & set(series[b])
        for key in KEYS:
            x = banks[key].astype(float)
            runs = [train(x, tr, te, truth, left, s) for s in SEEDS]
            out = {}
            for step in STEPS:
                law = np.mean([q[step] for q in runs], axis=0)
                np.testing.assert_allclose(law.sum(2), 1, atol=1e-6)
                assert not (law * (np.arange(21) > left[use, None, None])).any()
                out["p" + str(step)] = law
            np.savez(path(split, key), r=r[use], **out)
            print(split, key, torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
