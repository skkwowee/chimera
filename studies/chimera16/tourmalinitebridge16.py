"""Tourmalinite. Price explicit individual actions inside training.

Fit a logistic conversion in each outer training fold on current
phase, rosters, access and observed signed action totals. Its
coefficients are fixed for all neural fits. Inference substitutes
forecast actions for all ten players in those log odds. Compare
direct logistic, residual log odds and joint action training. Learn
only development. Positive signs favor the wounded side. Keep the
per-role contribution to log odds for diagnostic substitution.
Spectator-only information, no causal attribution.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tourmalinitenet16 import BATCH, SEEDS, SPLITS, STEPS, Net, features, load, tensor, transfer
from tourmaliniteprice16 import common, logistic, scale, team

MAIN = ("bridge", "pure", "direct", "multi", "casualty", "move")
TEST = (
    "shift",
    "stalled",
    "motion",
    "wrong",
    "silent",
    "misplaced",
    "physical",
    "noevent",
    "solo",
    "noage",
    "blind",
    "linear",
    "onlyloss",
    "onlysite",
    "strong",
    "slow",
)
CACHE = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path.cwd() / "outputs/chimera16"


def path(s, k):
    return CACHE / f"tourmalinitebridge-{s}-{k}-local.npz"


def data():
    z = transfer(load())
    z["32_ten_x"] = np.pad(z["data"][:, :, :3], ((0, 0), (0, 0), (5, 0)))[:, None]
    z["32_public"] = z["data"][:, 0, 242:245]
    return z


def price(z, s, mode):
    ours, theirs = team(z)
    sign = ours.astype("f") - theirs.astype("f")
    o = np.concatenate([z["ten_y"], z["go"]], 2).astype("f")
    totals = (o * sign[:, :, None]).sum(1)
    y = z["win"].astype("f")
    m = common(z)
    gates = np.ones(24, "f")
    if mode == "onlyloss":
        gates[np.arange(24) != 2] = 0
    if mode == "casualty":
        gates[12:] = 0
    if mode == "onlysite":
        gates[:12] = 0
    if mode == "move":
        gates[3:12] = 0
    priors, weights = [], []
    for tr in z["train_" + s]:
        x = scale(m, tr)(m)
        a = logistic(x[tr], y[tr])
        b = logistic(np.c_[x[tr], 2 * totals[tr] * gates], y[tr])
        priors.append(np.c_[x @ a, x @ b[:-24]])
        weights.append(2 * b[-24:] * gates)
    return np.stack(priors), np.stack(weights)


def fit(x, g, live, ally, y, win, prior, rate, split, key, seed):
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
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS * (2 if key == "slow" else 1), BATCH)) for a in tr]))
    ix = torch.arange(n, device=x.device)[:, None]

    def forward(k):
        f = ((x[k] - mean) * scale).clamp(-4, 4)
        if net.training:
            keep = torch.rand((n, k.shape[1], 1, x.shape[2]), device=x.device) >= 0.28
            f = f * keep / 0.72
        score, residual, _, _ = net(f, g[k], live[k], ally[k])
        weight = (2 * ally[k].float() - 1) * live[k]
        out = (score.sigmoid() * rate[:, None, None]).sum(3) * weight
        b = prior[ix, k]
        value = b[:, :, 1] + out.sum(2)
        return score, value, residual + b[:, :, 0], residual, out, b

    weights = tensor(np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25] + [0.35] * 12, "f"))
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, direct, residual, _, _ = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        cost = ((role * weights).sum(-1) * live[k]).sum(2) / 8
        loss = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        if key in ("direct", "multi"):
            loss = F.binary_cross_entropy_with_logits(direct, win[k], reduction="none") + 0.08 * residual.square()
        if key == "pure":
            loss = 0
        if key == "strong":
            loss *= 4
        obj = cost * (key != "direct") + loss
        obj.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, direct, _, out, b = forward(k)
            v = direct if key in ("direct", "multi") else value
            preds.append(torch.cat([v.sigmoid()[..., None], b, out], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    m = z["age"] == 32
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    args = (
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(ally),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s in SPLITS:
        te = z["test_" + s] & m
        valid = te.any(1)
        pricebank = {}
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            mode = key if key in ("move", "casualty", "onlyloss", "onlysite") else "full"
            if mode not in pricebank:
                pricebank[mode] = tuple(tensor(v[valid]) for v in price(z, s, mode))
            tr = z["train_" + s]
            split = tr[valid], te[valid]
            x = tensor(features(z, key))
            p = torch.stack([fit(x, *args, *pricebank[mode], split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 13)
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
