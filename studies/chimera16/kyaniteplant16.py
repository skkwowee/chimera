"""Kyanite. A clock for completing the plant after a gun injury.

Privileged spectator graph. Learn the conditional distribution of a
plant by two, eight or twenty seconds, or none by then, given the
two-second survivor counts. Marginalize over Jasper Both forecasts
at test. Plant and count targets are used on training minibatches
only. Flat does not condition on counts. No inventory and reassigned
inventory are controls for carrier-specific movement and exposure.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, indices, tensor
from kyanitebomb16 import OUT, load
from kyanitenet16 import features as role
from torch import nn
from torch.nn import functional as F

MAIN = ("plant", "flat", "missing", "rotate", "direct")
TEST = ("draw", "holder", "lag", "static", "physical", "silent", "wrong", "older", "edge", "no_route", "noaux")


def path(s, k):
    return OUT / f"kyaniteplant-{s}-{k}-local.npz"


def features(z, key):
    x, g = role(z, key if key != "rotate" else "plant")
    inv = z["inventory"].copy()
    if key == "rotate":
        inv = inv[np.arange(len(x))[:, None], indices(z["ten_live"])]
    if key == "lag":
        inv[:, :, :3] = 0
    if key == "holder":
        inv[:, :, 1:] = 0
    if key == "draw":
        inv[:, :, [0, 3]] = 0
    if key == "missing":
        inv[:] = 0
    if key == "no_route":
        x[:, :, -12:-2] = 0
    front = inv[:, :, 0]
    support = (front[:, :, None] * x[:, :, -12:-10]).sum(1)
    known = np.c_[z["matched"], z["post"], z["side"], support, front.sum(1)]
    shared = np.broadcast_to(known[:, None], (*x.shape[:2], known.shape[1]))
    return np.concatenate([x, inv, shared], 2).astype("f"), g


def branches():
    a, b = np.indices((6, 6)).reshape(2, -1)
    return np.c_[a / 4, b / 4, (a - b) / 2, a == 0, b == 0, a == 1, b == 1].astype("f")


class Net(nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 24)
        self.head = w(96, 24)
        self.context = w(7, 24)
        self.out = w(24, 4, 0.25)
        self.aux = w(24, 3, 0.3)
        self.win = w(96, 1, 0.15)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 4, device=DEVICE))
        self.prior = tensor(np.log(np.array([0.015, 0.07, 0.18, 0.735], "f")))

    def forward(self, x, g, live, condition):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        own, other = (g @ f).split(10, 2)
        h = F.silu(torch.cat([f, own, other], -1).flatten(1, 2) @ self.mix)
        aux = (h @ self.aux).view(n, m, 10, 3) - 1.8
        y = h.view(n, m, 2, 5, 24)
        w = live.view(n, m, 2, 5, 1)
        pooled = torch.cat([(y * w).sum(3) / 4, y.masked_fill(~w, -1e4).amax(3)], -1).flatten(2)
        win = (pooled @ self.win).squeeze(-1)
        bias = (condition.flatten(1, 2) @ self.context).view(n, m, -1, 24)
        state = F.silu((pooled @ self.head).unsqueeze(2) + bias)
        law = (state.flatten(1, 2) @ self.out).view(n, m, -1, 4) + 4 * self.bias + self.prior
        return law.log_softmax(-1), aux, win


def fit(x, g, live, y, code, end, win, offset, split, key, seed):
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
    row = torch.arange(n, device=DEVICE)[:, None]
    counts = tensor(branches() * (key not in ("flat", "direct")))

    def forward(k, q):
        law, aux, value = net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], q)
        return law, aux, value + offset[row, k]

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, aux, value = forward(k, counts[end[k]].unsqueeze(2))
        loss = -law.squeeze(2).gather(-1, code[k, None]).squeeze(-1)
        event = F.binary_cross_entropy_with_logits(aux, y[k], reduction="none")
        action = (event.sum(3) * live[k]).sum(2) / 8
        money = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        cost = loss * (key != "direct") + 0.3 * action * (key not in ("noaux", "direct")) + 0.25 * money
        cost.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            law, _, value = forward(k, counts[None, None].expand(*k.shape, 36, 7))
            preds.append(torch.cat([law.exp().flatten(2), value.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(z["ten_y"][:, :, [2, 6, 9]].astype("f")),
        tensor(z["planted"]),
        tensor(z["end"]),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = (
                torch.stack([fit(*inputs, *args, tensor(z["offset_" + s]), split, key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :144].reshape(-1, 36, 4).sum(2), 1, atol=2e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
