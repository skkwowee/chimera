"""Selenite. Does tactical context improve predictions over material?

At +32 or exact +38, first fit material within each training fold.
Fit friendly residual log odds on all training windows with a fixed
penalty toward that baseline. Hold the earlier and exact observations
of an entire game together. No opponent position or loadout. Report
all held development windows separately by time. Quiet reply assignment
is modeled only for the +38 windows. Transfer maps_series also excludes
all series appearing on the held map.
"""

import time

import numpy as np
import torch
from citrinevalue16 import logistic, scale
from history16 import development
from rhenitegear16 import SEEDS, Net, actors, labels, tensor
from rhenitewide16 import OUT
from rhenitewide16 import load as source
from torch.nn import functional as F

SPLITS = ("strict", "teams", "maps", "maps_series")
MAIN = ("correct", "neural", "winner", "peer", "blind", "solo")
TEST = (
    "old",
    "frozen",
    "early",
    "body",
    "quiet",
    "nostep",
    "nogun",
    "nohist",
    "noscreen",
    "flip",
    "strong",
    "weak",
    "free",
    "unmasked",
    "onlystart",
)


def path(s, k):
    return OUT / f"selenitegear-{s}-{k}-local.npz"


def transfer(z):
    d = development()[0].iloc[z["r"]]
    demo = d.series.to_numpy()
    arena = d["map"].to_numpy()
    te = np.array([arena == m for m in np.unique(arena)])
    tr = np.stack([~np.isin(demo, demo[i]) for i in te])
    assert not (tr & te).any() and (tr.sum(1) > 0).all() and (te.sum(0) == 1).all()
    z.update(train_maps_series=tr, test_maps_series=te)
    return z


def load():
    return transfer(source())


def material(z):
    p = z["x"][:, :, -1]
    a, b = z["counts"][:, :, -1].T
    h = z["live"]
    own = (p[:, :, 5:8] * h[:, :, None]).sum(1)
    return np.c_[a, b, a - b, np.log(a / b), a == 1, b == 1, z["side"], z["clock"], own, own / a[:, None]]


def offset(z, s, x):
    y = z["win"].astype("f")
    start = []
    for tr in z["train_" + s]:
        w = scale(x, tr)(x)
        start.append(w @ logistic(w[tr], y[tr]))
    return np.stack(start)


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
        law, v, change = net(F.dropout(scaled, 0.22, net.training and key != "unmasked"), live[k], helpful[k], quiet[k])
        prior = base.gather(1, k) * (key != "neural")
        return law, v + prior, change, v

    reg = dict(strong=0.25, weak=0.02, free=0, neural=0).get(key, 0.08)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, value, netchange, residual = forward(k)
        bce = F.binary_cross_entropy(law.clamp(1e-7, 1 - 1e-7), y[k], reduction="none")
        basic = (bce[:, :, :, :6] * live[k, ..., None]).sum((2, 3)) / 4
        if key == "direct":
            comp = bce[:, :, :, 6:].sum(2)
        else:
            obs = y[k, :, 6:]
            mass = law[:, :, :, 6:]
            comp = (
                -(obs * mass.clamp_min(1e-7).log()).sum(2) - (1 - obs.sum(2)) * (1 - mass.sum(2)).clamp_min(1e-7).log()
            )
        money = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        change = -netchange.gather(-1, delta[k].unsqueeze(-1)).squeeze(-1)
        cost = (basic * (key != "single") + 0.45 * comp.sum(2) + 0.4 * change) * (key != "winner") + 0.55 * (
            money + reg * residual.square()
        )
        cost.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(128, 1):
            law, value, change, _ = forward(k)
            preds.append(torch.cat([law.flatten(2), value.sigmoid()[..., None], change.exp()], 2))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    change = 1 + np.sign(z["them"] - z["us"])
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
        b = offset(z, s, material(z))
        base = tensor(b)
        prior = b[split[1]][np.argsort(np.where(split[1])[1])]
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, base, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(z["r"]), 54) and p.min() >= 0 and p.max() <= 1
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], exact=z["exact"], base=prior, pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
