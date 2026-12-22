"""Selenite. Can learning to rescue a teammate price the round?

Predict the joint distribution of reply type and signed change in the
numbers advantage by +128. Price a path using only training associations
conditional on material. At prediction, integrate all fifteen states.
No realized held outcome conditions a prediction. Compare optimizing
the pathway alone, adding supervision for each friendly player, and
also feeding win gradients through the fitted conversion table.
"""

import time

import numpy as np
import torch
from peridotgear16 import DEVICE
from scipy.special import expit
from selenitegear16 import OUT, SEEDS, SPLITS, actors, labels, load, logistic, material, scale, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("link", "pure", "team", "blind")
TEST = ("peer", "old", "frozen", "body", "nostep", "nogun", "noscreen", "quiet", "nohist", "solo", "early", "money")


def path(s, k):
    return OUT / f"selenitepath-{s}-{k}-local.npz"


def state(z):
    helpmate = z["live"] & (np.arange(5) != z["v"][:, None] % 5)
    hit = (z["hit"] <= 128) & helpmate
    safe = hit & (z["lost"] > 128)
    fast = safe & (z["hit"] <= 64)
    trade = z["trade"] & helpmate
    reply = np.select([trade.any(1), fast.any(1), safe.any(1), hit.any(1)], [4, 3, 2, 1], 0)
    return 3 * reply + 1 + np.sign(z["them"] - z["us"])


def convert(z, s, code, mode="all"):
    x = material(z)
    y = z["win"].astype("f")
    start = []
    cat = np.arange(15)
    rise = np.eye(3, dtype="f")[cat % 3]
    reply = np.eye(5, dtype="f")[cat // 3]
    cross = np.eye(15, dtype="f")
    design = dict(all=np.c_[2 * rise, 2 * reply, cross], rise=2 * rise, reply=2 * reply)[mode]
    for tr in z["train_" + s]:
        w = scale(x, tr)(x)
        theta = logistic(np.c_[w[tr], design[code[tr]]], y[tr])
        d = w.shape[1]
        start.append(expit((w @ theta[:d])[:, None] + (design @ theta[d:])[None]))
    return np.stack(start)


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.summary = w(64, 24)
        self.out = w(24, 10, 0.35)
        self.win = w(24, 15, 0.3)
        self.bias = nn.Parameter(torch.zeros(n, 1, 10, device=DEVICE))
        self.shift = nn.Parameter(torch.zeros(n, 1, 15, device=DEVICE))
        self.offset = tensor(np.array([-1, 0, -1, -4, -4, -5, -4, -3, -3, -4, -3, -3, -5, -4, -4], "f"))
        self.prior = tensor(np.array([-1.7, -2, -2.4, -3, -3.3, -3, -3.5, -4, -4, -3.5], "f"))

    def forward(self, x, live, helpful, quiet):
        n, m = x.shape[:2]

        def pool(v):
            return (v * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 5, 32)
        ctx = pool(a).unsqueeze(2).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "solo")], 3).flatten(1, 2) @ self.summary)
        win = pool(h.view(n, m, 5, 24)) @ self.win
        raw = (h @ self.out + self.prior + 4 * self.bias).view(n, m, 5, 10)
        permitted = torch.stack([live, live, helpful, quiet], 3)
        score = raw[:, :, :, 6:].masked_fill(~permitted, -1.0e4)
        p = F.pad(score, (0, 0, 0, 1)).softmax(2)[:, :, :5]
        return torch.cat([raw[:, :, :, :6].sigmoid(), p], 3), (win + 3 * self.shift + self.offset).log_softmax(-1)


def fit(x, live, helpful, quiet, y, win, delta, base, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (128, 64)) for a in tr]))

    def forward(k):
        scaled = ((x[k] - mean) * scale).clamp(-4, 4)
        return net(F.dropout(scaled, 0.22, net.training), live[k], helpful[k], quiet[k])

    fold = torch.arange(n, device=x.device)[:, None]
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, netchange = forward(k)
        bce = F.binary_cross_entropy(law.clamp(1e-7, 1 - 1e-7), y[k], reduction="none")
        basic = (bce[:, :, :, :6] * live[k, ..., None]).sum((2, 3)) / 4
        obs = y[k, :, 6:]
        mass = law[:, :, :, 6:]
        comp = -(obs * mass.clamp_min(1e-7).log()).sum(2) - (1 - obs.sum(2)) * (1 - mass.sum(2)).clamp_min(1e-7).log()
        value = (netchange.exp() * base[fold, k]).sum(-1)
        money = F.binary_cross_entropy(value.clamp(1e-7, 1 - 1e-7), win[k], reduction="none")
        change = -netchange.gather(-1, delta[k].unsqueeze(-1)).squeeze(-1)
        coef = dict(pure=0, team=0, money=5).get(key, 1.0)
        cost = (basic + 0.45 * comp.sum(2)) * (key != "team") + change + coef * money
        cost.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(128, 1):
            _, change = forward(k)
            preds.append(change.exp())
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    change = state(z)
    args = (
        tensor(z["live"]),
        tensor(z["live"] & (np.arange(5) != z["v"][:, None] % 5)),
        tensor(z["quiet"]),
        tensor(labels(z)),
        tensor(z["win"].astype("f")),
        tensor(change),
    )
    for s in SPLITS:
        split = z["train_" + s], z["test_" + s]
        b = convert(z, s, change)
        base = tensor(b)
        prior = b[split[1]][np.argsort(np.where(split[1])[1])]
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, base, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(z["r"]), 15) and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], exact=z["exact"], base=prior, pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
