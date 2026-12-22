"""Jasper. Forecast remaining HP, equipment at risk and site access.

Privileged ten-slot graph, +16 development injury decision. Estimate
individual survival, then fraction of current HP lost among survivors
and their route access to both sites. Learn an auxiliary residual
over the fold-specific material win log odds. Compare direct residual,
no site input, no motion, and ownership and information controls.
"""

import time

import numpy as np
import torch
from ilmenitecross16 import features as connected
from ilmeniteten16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, tensor
from ilmeniteten16 import features as base
from jasperbank16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("field", "direct", "plain_site", "blind", "cross", "wall")
TEST = (
    "frozen",
    "motion",
    "shuffle",
    "wrong",
    "mean",
    "silent",
    "early",
    "alone",
    "prior_site",
    "nosite",
    "action",
    "raw",
)


def path(s, k):
    return OUT / f"jasperfield-{s}-{k}-local.npz"


def features(z, k):
    x, g = (connected if k == "cross" else base)(z, k)
    site = z["location"].copy()
    if k == "nosite":
        site[:] = 0
    if k in ("plain_site", "frozen", "motion"):
        site[:, :, 6:] = 0
    if k == "prior_site":
        site[:, :, 8:] = site[:, :, 6:8]
    return np.concatenate([x, site], 2), g


def labels(z):
    return np.concatenate([z["ten_y"], z["fraction"][:, :, None], z["tail"], z["occupied"]], 2).astype("f")


class Net(nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 32)
        self.final = w(32, 17, 0.2)
        self.win = w(64, 1, 0.2)
        self.bias = nn.Parameter(torch.zeros(n, 1, 17, device=DEVICE))
        self.prior = tensor(
            np.array([-3, -2.4, -1.8, -1, -0.5, -2, -1.4, -1.95, -2.1, -4, -4, -1.8, -2.6, -1, -2, -1.8, -2.8], "f")
        )

    def forward(self, x, graph, live, ally):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        a, b = (graph @ f).split(10, 2)
        h = F.silu(torch.cat([f, a, b], -1).flatten(1, 2) @ self.mix)
        logits = (h @ self.final + self.prior + 4 * self.bias).view(n, m, 10, 17)

        def pool(mask):
            return (h.view(n, m, 10, 32) * mask[..., None]).sum(2) / 4

        win = torch.cat([pool(live & ally), pool(live & ~ally)], -1) @ self.win
        return logits, win.squeeze(-1)


def fit(x, g, live, ally, y, win, offset, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], ally[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25], "f")
    weights = np.r_[weights, np.array([1.3, 0.45, 0.45, 0.4, 0.4], "f")]
    row = torch.arange(n, device=DEVICE)[:, None]
    if key == "direct":
        weights[:] = 0
    weight = tensor(weights)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        reduced = role * weight
        cost = ((reduced[..., :12].sum(-1) + reduced[..., 12:].sum(-1) * (1 - y[k][..., 2])) * live[k]).sum(2) / 8
        value = value + offset[row, k]
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        loss = cost + 0.35 * aux * (key != "action")
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value = forward(k)
            prob = score.sigmoid() * live[k][..., None]
            preds.append(torch.cat([prob.flatten(2), (value + offset[row, k]).sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(labels(z)),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = (
                torch.stack(
                    [fit(*inputs, *args, tensor(z["offset_" + s] * (key != "raw")), split, key, seed) for seed in SEEDS]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            assert not p[:, :170].reshape(-1, 10, 17)[~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
