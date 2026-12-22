"""Kyanite. Predict survival, HP loss and change in access to both sites.

Use the +16 ten-player spectator graph. Keep the Jasper site ordering
and last available poses through the two-second deadline. Fit residual
changes from current access and a distance baseline for occupation
within 500 units. Compare the same network with absolute predictions,
current position only, older or reversed closing speeds and mixed-up
motion. Do not use privileged information in player advice.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, indices, tensor
from jasperbank16 import OUT, load
from jasperfield16 import Net, labels
from jaspergate16 import features as gate
from scipy.special import logit
from torch.nn import functional as F

MAIN = ("delta", "absolute", "static", "physical", "screen", "direct")
TEST = (
    "reverse",
    "prior",
    "swap",
    "pose",
    "slip",
    "edge",
    "misplaced",
    "clear",
    "silent",
    "wrong",
    "older",
    "action",
    "raw",
    "route",
    "presence",
)


def path(s, k):
    return OUT / f"kyanitenet-{s}-{k}-local.npz"


def features(z, k):
    x, g = gate(z, k)
    site = z["location"].copy()
    if k == "reverse":
        site[:, :, 6:] *= -1
    if k == "prior":
        site[:, :, 8:] = site[:, :, 6:8]
    if k == "swap":
        site[:, :, 6:] = site[np.arange(len(x))[:, None], indices(z["ten_live"]), 6:]
    if k in ("pose", "static"):
        x[:, :, 15:42] = 0
    if k in ("static", "slip"):
        site[:, :, 6:] = 0
    shared = np.broadcast_to(z["cost"][:, None, 11:13], (*x.shape[:2], 2))
    return np.concatenate([x, site, shared], 2).astype("f"), g


def anchor(z, k):
    b = np.zeros((*z["ten_live"].shape, 17), "f")
    if k not in ("absolute", "presence"):
        b[:, :, 13:15] = logit(z["available"].clip(0.002, 0.98)) + np.array([1.0, 2.0])
    if k not in ("absolute", "route"):
        b[:, :, 15:17] = ((500 - z["location"][:, :, 2:4]) / 130).clip(-6, 5) + np.array([1.8, 2.8])
    return b


def fit(x, g, prior, live, ally, y, win, offset, split, key, seed):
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
        q, v = net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], ally[k])
        return q + prior[k], v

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
            inputs = tensor(x), tensor(g), tensor(anchor(z, key))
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
