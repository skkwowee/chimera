"""Malachite. At injury, predict a quiet helper's joint response.

Turn within 32 ticks, then a possible centered view of the shooter
at +40..64 and whether the helper has fired by +64. Final states
separate no damage from early and late first hits and surviving
trades. Firing by +64 may precede the turn. Only late hits supply
strict temporal order. At test integrate all 3 x 4 x 7 paths.
A direct head predicts the marginal outcomes and side win. No
actual future action enters held forecasts. Development only.
"""

import time

import numpy as np
import torch
from garnetnet16 import DEVICE, SEEDS, SPLITS, tensor
from malachitereact16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "unsigned", "direct", "independent", "motion")
TEST = ("wrong", "old", "flip", "simple", "nostep", "noscreen", "nohist", "plain", "turnonly", "winner")


def path(s, k):
    return OUT / f"malachitechain-{s}-{k}-local.npz"


def features(z, key):
    sound = key not in ("motion", "plain")
    x = z["direction"].copy()
    if key in ("wrong", "old", "flip"):
        x = z[key]
    if key == "simple":
        x[:, 7:] = 0
    if key == "noscreen":
        x[:, 7:] = 0
    return np.c_[
        z["motion"],
        z["screen"] * (key not in ("motion", "noscreen")),
        z["history"] * (sound and key != "nohist"),
        z["steps"] * (sound and key != "nostep"),
        z["mag"] * sound,
        x * (sound and key != "unsigned"),
    ].astype("f")


def labels(z):
    a = (z["turn"] > 0) * 1 + (z["turn"] < 0) * 2
    b = (z["late"] <= 64) * 2 + (z["shot"] <= 64)
    hit = z["hit"] < 999
    late = hit & (z["hit"] > 64)
    end = hit * 1 + late * 3 + z["clean"] + z["trade"]
    assert np.all(~z["trade"] | z["clean"])
    return np.c_[a, b, end, z["win"]].astype("int64")


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.body = w(width, 48)
        self.head = w(48, 32)
        self.out = w(32, 15, 0.3)
        self.link = w(32, 19, 0.1)
        self.turn = nn.Parameter(torch.zeros(n, 1, 3, 4, device=DEVICE))
        self.impact = nn.Parameter(torch.zeros(n, 1, 12, 7, device=DEVICE))
        self.bias = nn.Parameter(torch.zeros(n, 1, 15, device=DEVICE))
        self.prior = tensor(
            np.log(
                np.array(
                    [0.8, 0.1, 0.1, 0.7, 0.22, 0.015, 0.065, 0.955, 0.005, 0.012, 0.01, 0.003, 0.009, 0.006, 1], "f"
                )
            )
        )

    def forward(self, x):
        n, m = x.shape[:2]
        h = F.silu(F.silu(x @ self.body) @ self.head)
        a, b, c, v = (h @ self.out + 4 * self.bias + self.prior).split([3, 4, 7, 1], 2)
        q, r = (h @ self.link).split([12, 7], 2)
        joint = self.key not in ("direct", "independent", "winner", "turnonly")
        b = b[:, :, None, :] + (q.reshape(n, m, 3, 4) + 6 * self.turn) * joint
        c = c[:, :, None, :] + (r[:, :, None, :] + 8 * self.impact) * joint
        return a.log_softmax(-1), b.log_softmax(-1), c.log_softmax(-1), v.squeeze(-1)


def fit(x, y, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    w = w / w.sum(1, keepdim=True)
    mean = (w @ x)[:, None]
    scale = ((w @ x.square())[:, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.18, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (160, 96)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4))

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
