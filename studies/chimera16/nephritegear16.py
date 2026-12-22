"""Nephrite. Do current weapons and readiness improve linked hazards?

Spectator current inventory, fire, utility, HP and aim at +32.
Fit Jasper linked first and subsequent losses. Add one auxiliary
forecast for remaining HP lost conditional on surviving. Exact HP
is observed at +160 or the final sampled pose in a shorter round.
No later state is passed as an input. Retained gear in the pricing
study refers to starting gear belonging to a surviving actor.
"""

import time

import numpy as np
import pandas as pd
import torch
from ilmeniteten16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, indices, tensor
from malachitenet16 import at, targets
from malachitenet16 import features as prior
from nephritekit16 import OUT, load
from refugegrid16 import read
from torch import nn
from torch.nn import functional as F

MAIN = ("kit", "zero", "swap", "impact", "direct")
TEST = ("guns", "utility", "hand", "carried", "nohp", "silent", "wrong", "motion", "physical", "misplaced", "start")


def path(s, k):
    return OUT / f"nephritegear-{s}-{k}-local.npz"


def fraction(z):
    a = read()
    ix = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    h = np.searchsorted(a["off"], np.minimum(160, a["remaining"][ix]), side="right") - 1
    hp = a["x"][ix, h, :, 5]
    now = at(z, 32)["ten_x"][:, -1, :, 5]
    survive = z["ten_live"] & ~z["ten_y"][:, :, 2]
    assert ((hp[survive] > 0) & (hp[survive] <= now[survive])).all()
    return (1 - hp / now.clip(1)).clip(0, 1) * survive


def features(z, k):
    x, g = prior(z, k)
    kit = z["kit0" if k in ("impact", "start") else "kit32"].copy()
    if k == "swap":
        kit = kit[np.arange(len(x))[:, None], indices(z["ten_live"])]
    if k == "zero":
        kit[:] = 0
    if k == "guns":
        kit[:, :, :2] = 0
        kit[:, :, 10:16] = 0
    if k == "utility":
        kit[:, :, 2:10] = 0
        kit[:, :, 16] = 0
    if k == "hand":
        kit[:, :, [0, 1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15]] = 0
    if k == "carried":
        kit[:, :, [2, 4, 6, 8, 16]] = 0
    return np.concatenate([x, kit], 2).astype("f"), g


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 32)
        self.final = w(32, 13, 0.2)
        self.win = w(64, 1, 0.2)
        self.bias = nn.Parameter(torch.zeros(n, 1, 13, device=DEVICE))
        self.prior = tensor(np.array([-3, -2.4, -1.8, -1, -0.5, -2, -1.4, -1.95, -2.1, -4, -4, -1.8, -2.5], "f"))
        self.key = key
        self.open = w(32, 1, 0.2)
        self.rest = w(32, 1, 0.2)
        self.q = w(32, 8, 0.3)
        self.k = w(32, 8, 0.3)
        self.pair = nn.Parameter(torch.zeros(n, 1, 1, 1, 3, device=DEVICE))
        self.side = tensor((np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5).astype("f"))

    def forward(self, x, graph, live, ally):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        a, b = (graph @ f).split(10, 2)
        h = F.silu(torch.cat([f, a, b], -1).flatten(1, 2) @ self.mix)
        logits = (h @ self.final + self.prior + 4 * self.bias).view(n, m, 10, 13)

        def pool(mask):
            return (h.view(n, m, 10, 32) * mask[..., None]).sum(2) / 4

        win = torch.cat([pool(live & ally), pool(live & ~ally)], -1) @ self.win
        lead = (h @ self.open).view(n, m, 10) - 1.5
        first = F.pad(lead.masked_fill(~live, -1.0e4), (0, 1)).log_softmax(-1)
        joint = (h @ self.q).view(n, m, 10, 8) @ (h @ self.k).view(n, m, 10, 8).transpose(2, 3) / 8**0.5
        edge = graph[:, :, :10] - graph[:, :, 10:]
        extra = self.pair[..., 0] * self.side + self.pair[..., 1] * edge + self.pair[..., 2] * edge.transpose(2, 3)
        score = (h @ self.rest).view(n, m, 1, 10) - 2.8
        later = score + joint * (self.key not in ("free", "nodot")) + 4 * extra * (self.key not in ("free", "noedge"))
        return logits, win.squeeze(-1), first, later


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
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], ally[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25, 1.0], "f")
    pick = tensor(np.eye(11, dtype="f")[:, :10])
    diagonal = tensor(np.eye(10, dtype=bool))
    weight = tensor(weights)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, first, later = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        targets = role * weight
        cost = ((targets[..., :12].sum(-1) + targets[..., 12] * (1 - y[k][..., 2]) * (key != "nohp")) * live[k]).sum(
            2
        ) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        which = branch[k]
        chosen = pick[which]
        ll = -first.gather(-1, which[..., None]).squeeze(-1)
        risk = (later * chosen[..., None]).sum(2)
        log = F.binary_cross_entropy_with_logits(risk, y[k][..., 2], reduction="none")
        follow = (log * live[k] * (1 - chosen)).sum(2) * (which != 10)
        loss = (ll + follow + 0.9 * cost) * (key != "direct") + 0.35 * aux
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, first, later = forward(k)
            conditional = later.sigmoid() * live[k].unsqueeze(2)
            conditional = conditional.masked_fill(diagonal, 1.0)
            preds.append(
                torch.cat(
                    [first.exp(), conditional.flatten(2), score[..., 12].sigmoid(), value.sigmoid()[..., None]], -1
                )
            )
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], fraction(z)[:, :, None]], 2).astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, tensor(targets(z)), split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
