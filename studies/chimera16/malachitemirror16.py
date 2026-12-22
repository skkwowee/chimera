"""Malachite. Left-right symmetric reaction model for a quiet ally.

Reflect relative yaw, lateral motion and angular reports within
the local feature representation. Keep invariant statistics and
distances. Evaluate both orientations, reverse the turn classes of
the reflected branch and average log probabilities before normalizing.
Apply this inside every training and inference pass. No map identity.
Test with randomized reports, teammate swaps and historical cues.
"""

import time

import numpy as np
import torch
from malachitechain16 import OUT, SEEDS, SPLITS, Net, features, labels, load, tensor
from torch.nn import functional as F

MAIN = ("mirror", "unsigned", "wrong")
TEST = ("simple", "old", "motion", "flip", "independent", "direct")


def path(s, k):
    return OUT / f"malachitemirror-{s}-{k}-local.npz"


def reflection(width):
    # Motion from Labradorite base, screen history, step/gun
    # history, latest step, unsigned gun and signed interactions.
    spans = [96, 13, 64, 16, 11, 29]
    assert sum(spans) == width
    sign = np.ones(width, "f")
    motion = [21, 42, 50, 52, 55, 56, 59, 61, 62, 83, 89, 94]
    for j in (64, 70, 76):
        motion.extend([j, j + 1, j + 3, j + 4])
    odd = [
        motion,
        [11, 12],
        [16 * i + j for i in range(4) for j in range(9, 16)],
        list(range(9, 16)),
        [],
        [*range(9), 12, 13, 14, 15, 17, 19, 23, 24, 25],
    ]
    for start, idx in zip(np.cumsum([0] + spans[:-1]), odd, strict=True):
        if idx:
            sign[start + np.array(idx)] = -1
    assert (sign * sign == 1).all()
    return sign


def fit(x, y, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    w = w / w.sum(1, keepdim=True)
    sign = tensor(reflection(x.shape[1]))
    mean = (w @ x)[:, None] * (sign > 0)
    scale = ((w @ x.square())[:, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.18, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (160, 96)) for a in tr]))

    def forward(k):
        h = ((x[k] - mean) * scale).clamp(-4, 4)
        m = h.shape[1]
        a, b, c, v = net(torch.cat([h, h * sign], 1))

        def sym(q):
            p, r = q.split(m, 1)
            return (0.5 * (p + torch.cat([r[:, :, :1], r[:, :, 2:], r[:, :, 1:2]], 2))).log_softmax(-1)

        return sym(a), sym(b), sym(c.view(n, 2 * m, 3, 4, 7)).flatten(2, 3), (v[:, :m] + v[:, m:]) / 2

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        a, b, c, v = forward(k)
        i, j, l, win = y[k].unbind(-1)

        def get(p, t):
            return p.gather(-1, t[..., None]).squeeze(-1)

        turn = -get(a, i)
        shoot = -get(b.flatten(2), i * 4 + j)
        action = -get(c.flatten(2), (i * 4 + j) * 7 + l)
        money = F.binary_cross_entropy_with_logits(v, win.float(), reduction="none")
        cost = (
            (turn + shoot) * (key not in ("direct", "winner"))
            + action * (key not in ("turnonly", "winner"))
            + 0.4 * money
        )
        cost.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(256, 1):
            a, b, c, v = forward(k)
            law = (a.unsqueeze(-1) + b).flatten(2).unsqueeze(-1) + c
            preds.append(torch.cat([law.exp().flatten(2), v.sigmoid()[..., None]], 2))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    y = tensor(labels(z))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x = tensor(features(z, key))
            p = torch.stack([fit(x, y, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :84].sum(1), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], j=z["j"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
