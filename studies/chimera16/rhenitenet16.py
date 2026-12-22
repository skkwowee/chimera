"""Rhenite. Enlarge ten-player training with earlier injury clocks.

Hold +32 evaluation fixed. Every earlier training wound has its own
two-second horizon. Strict partitions exclude both teams, event and
map across all ages. Early uses +16 only, initial uses only the injury.
Single uses +32 only. Pool adds both earlier ages. Preserve raw
friendly and opponent histories only for spectator replay research.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import indices
from jaspernet16 import BATCH, SEEDS, SPLITS, STEPS, Net, targets, tensor
from rhenitebank16 import OUT, load
from torch.nn import functional as F

MAIN = ("pool", "single", "early", "initial", "direct")
TEST = (
    "recent",
    "dense",
    "free",
    "heavy",
    "full",
    "motion",
    "physical",
    "silent",
    "wrong",
    "misplaced",
    "long",
    "noage",
    "nophase",
    "noevent",
)


def path(s, k):
    return OUT / f"rhenitenet-{s}-{k}-local.npz"


def features(z, k):
    x = np.pad(z["data"], ((0, 0), (0, 0), (0, 3)))
    if k != "noage":
        x[:, :, 245:] = np.eye(3)[z["age"] // 16, None, :]
    if k != "dense":
        for start in range(82, 242, 40):
            keep = [0, 1, 5, 6, 7, 9, 10, 11, 12, 14, 17, 19]
            x[:, :, start + np.setdiff1d(np.arange(40), keep)] = 0
        x[:, :, 24:42] = 0
        x[:, :, 42:48] = z["data"][:, :, 42:66].reshape(len(x), 10, 6, 4).sum(3)
        x[:, :, 48:66] = 0
    if k == "nophase":
        x[:, :, 242:] = 0
    if k == "noevent":
        x[:, :, 42:66] = 0
    if k == "motion":
        x[:, :, 15:42] = 0
    if k == "physical":
        x[:, :, 162:242] = 0
    if k == "silent":
        x[:, :, 66:82] = 0
    if k == "wrong":
        x[:, :, 66:82] = x[np.arange(len(x))[:, None], indices(z["ten_live"]), 66:82]
    if k == "misplaced":
        x[:, :, 162:242] = x[np.arange(len(x))[:, None], indices(z["ten_live"]), 162:242]
    return x


def fit(x, g, live, ally, y, win, branch, split, key, seed):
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
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS * 2 if key == "long" else STEPS, BATCH)) for a in tr]))
    drop = dict(full=0, light=0.12, heavy=0.45).get(key, 0.28)
    width = x.shape[2]
    prob = torch.ones((1, 1, 1, width), device=x.device) * drop
    if key == "bodyonly":
        prob[:, :, :, 42:] = 0
    if key == "historyonly":
        prob[:, :, :, :42] = 0

    def forward(k):
        f = ((x[k] - mean) * scale).clamp(-4, 4)
        if net.training:
            keep = torch.rand((n, k.shape[1], 10 if key == "actor" else 1, width), device=x.device) >= prob
            f = f * keep / (1 - prob)
        return net(f, g[k], live[k], ally[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25], "f")
    pick = tensor(np.eye(11, dtype="f")[:, :10])
    diagonal = tensor(np.eye(10, dtype=bool))
    weight = tensor(weights)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, first, later = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        targets = role * weight
        cost = (targets.sum(-1) * live[k]).sum(2) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        which = branch[k]
        chosen = pick[which]
        ll = -first.gather(-1, which[..., None]).squeeze(-1)
        risk = (later * chosen[..., None]).sum(2)
        log = F.binary_cross_entropy_with_logits(risk, y[k][..., 2], reduction="none")
        follow = (log * live[k] * (1 - chosen)).sum(2) * (which != 10)
        loss = (ll + follow + 0.9 * cost * (key != "norole")) * (key != "direct") + 0.35 * aux
        loss.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, first, later = forward(k)
            conditional = later.sigmoid() * live[k].unsqueeze(2)
            conditional = conditional.masked_fill(diagonal, 1.0)
            preds.append(torch.cat([first.exp(), conditional.flatten(2), value.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    m = z["age"] == 32
    args = (
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x = tensor(features(z, key))
            p = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 112)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
