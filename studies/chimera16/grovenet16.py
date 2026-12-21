"""Predict timed exposure, exchanges, movement and the round. Development only.

At 0.5, 2 and 5 seconds resolve each actor's first event with conditional
hazards for seven tasks. Apply a survival gate for occupancy, closing,
leaving and surviving without taking an opposing firearm hit. The
marginals do not constrain which players exchange damage. Keep live
and dead slots at their original index. Training masks are never needed
at inference. Batch outer folds as independent parameter sets.

Drive includes a reduced round loss. Local drops the round objective.
Stale withholds the two movement intervals to the selected sites. Peer
cycles the extra site and movement features among living teammates.
Muted removes the directed cue channel only. Plain drops the extra
peer messages but retains both team sums. Hold all other individual
attributes, input widths, steps and three seeds fixed in these refits.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuaryarm16 import features
from estuarynet16 import BATCH, DEVICE, POINTS, SEEDS, SPLITS, data, tensor
from fordedge16 import graph
from fordnet16 import Messenger
from gapfresh16 import rotate
from grovegrid16 import FILE
from history16 import OUT
from torch import nn
from torch.nn import functional as F

KEYS = ("drive", "local", "stale", "peer", "muted", "plain")


def prepare():
    with np.load(OUT / "estuarybank-local.npz") as f:
        z = dict(f)
    for path, cols in [(FILE, ["site", "motion", "y", "plant"]), (OUT / "fordedge-local.npz", ["press"])]:
        with np.load(path) as f:
            for k in ("r", "tick"):
                np.testing.assert_array_equal(f[k], z[k])
            z.update({k: f[k] for k in cols})
    fixed, dyn, _ = features(z)
    z["extra"] = np.concatenate([fixed, dyn], axis=2).astype("f") * z["live"][:, :, None]
    return z


def pack(z, split, key):
    motion = z["motion"] * (key != "stale")
    access = np.concatenate([z["site"], motion], axis=2)
    if key == "peer":
        access = np.take_along_axis(access, rotate(z["live"])[:, :, None], axis=1) * z["live"][:, :, None]
    t = dict(z)
    t["trade"] = np.concatenate([z["trade"], z["extra"], access], axis=2)
    route = graph(z, "quiet" if key == "muted" else "press") * (key != "plain")
    other = data(t, "grove", split)
    y = z["y"].astype("f")
    # Never condition the first-event hazard on future survival.
    mask = np.ones_like(y)
    mask[:, :, 1:, :7] = 1 - y[:, :, :-1, :7]
    mask[:, :, :, 7:] = 1 - y[:, :, :, 0, None]
    mask *= z["live"][:, :, None, None]
    mask *= np.array([2.0, 1.0, 1.2, 1.0, 1.0, 0.7, 0.5, 1.0, 0.65, 0.65, 0.5], dtype="f")
    mask /= z["live"].sum(1)[:, None, None, None] * 3
    assert np.all(y[:, :, :, :7] == np.maximum.accumulate(y[:, :, :, :7], axis=2))
    return other, tensor(route), tensor(y), tensor(mask), tensor((z["plant"] <= 960).astype("f"))


class Outlook(Messenger):
    def __init__(self, n, width):
        super().__init__(n, width)
        self.head = nn.Parameter(torch.randn(n, 16, 40, device=DEVICE) * 0.035)
        init = [-2.6, -2.6, -4.0, -2.0, -2.0, -1.2, -0.8, -2.0, -1.4, -2.0, 2.0]
        self.prior = tensor([0.0, 0.0] + init * 3 + [0.0] * 5)

    def forward(self, x, live, offset, edge):
        n, m = live.shape[:2]
        h = F.silu(x.reshape(n, m * 10, -1) @ self.a + self.bias)
        h = F.dropout(h, p=0.18, training=self.training)
        h = F.silu(h @ self.b) * live.reshape(n, m * 10, 1)
        team = h.view(n, m, 2, 5, 24).sum(3).view(n, m * 2, 24)
        msg = (team @ self.c).view(n, m, 2, 16) + (team @ self.e).view(n, m, 2, 16).flip(2)
        v = ((h @ self.local).view(n, m, 2, 5, 16) + 0.4 * msg.unsqueeze(3)).view(n, m * 10, 16)
        directed = edge.view(n * m, 40, 10) @ h.view(n * m, 10, 24)
        path = directed.view(n * m, 4, 10, 24).transpose(1, 2).reshape(n, m * 10, 96)
        raw = (F.silu(v + path @ self.route) @ self.head).view(n, m, 10, 40) + self.prior
        slot = raw[:, :, :, 0] * live * self.sign
        plant = (raw[:, :, :, 1] * live).sum(-1) - 2.1
        return offset + slot.sum(-1), plant, raw[:, :, :, 2:35].view(n, m, 10, 3, 11), slot


def decode(p):
    # Only applied to the current held predictions.
    first = 1 - torch.cumprod(1 - p[..., :7], dim=-2)
    state = p[..., 7:] * (1 - first[..., :1])
    return torch.cat([first, state], dim=-1)


def one(inputs, seed, key):
    base, edge, y, mask, plant = inputs
    train, test, x, live, win, _, offset, mu, norm = base
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = len(train)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(POINTS), BATCH)) for a in train]))
    m = test.sum(1).max()
    valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in test]))
    fold = tensor(np.arange(n))[:, None]
    net = Outlook(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.07, fused=True)

    def batch(idx):
        v = ((x[idx] - mu) * norm).clamp(-5, 5)
        return net(v, live[idx], offset[fold, idx], edge[idx])

    results = {}
    loc = tensor(np.arange(m))[None, :] < tensor(test.sum(1))[:, None]
    back = np.argsort(np.where(test)[1])
    bce = F.binary_cross_entropy_with_logits
    for step in range(1, max(POINTS) + 1):
        idx = draws[:, step - 1]
        opt.zero_grad(set_to_none=True)
        w, p, a, c = batch(idx)
        winloss = bce(w, win[idx], reduction="none")
        plantloss = bce(p, plant[idx], reduction="none")
        local = (bce(a, y[idx], reduction="none") * mask[idx]).sum((2, 3, 4))
        reg = 0.08 * c.square().sum(-1)
        loss = local + 0.15 * plantloss + reg + (0 if key == "local" else 0.4) * winloss
        loss.mean(1).sum().backward()
        opt.step()
        if step in POINTS:
            net.eval()
            with torch.no_grad():
                w, p, a, _ = batch(valid)
                result = (w.sigmoid(), p.sigmoid(), decode(a.sigmoid()))
                results[step] = tuple(t[loc].cpu().numpy()[back] for t in result)
            net.train()
    return results


def file(split, key):
    return OUT / f"grovenet-{split}-{key}-local.npz"


def train(z, split, key):
    start = time.monotonic()
    inputs = pack(z, split, key)
    use = inputs[0][1].any(0)
    runs = [one(inputs, s, key) for s in SEEDS]
    out = dict(r=z["r"][use], tick=z["tick"][use])
    for step in POINTS:
        for j, name in enumerate(["win", "plant", "actor"]):
            v = np.stack([run[step][j] for run in runs])
            assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
            out[name + str(step)] = v.mean(0)
            if j == 0:
                out["seeds" + str(step)] = v
    np.savez(file(split, key), **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=KEYS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = prepare()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else KEYS:
            train(z, split, key)


if __name__ == "__main__":
    main()
