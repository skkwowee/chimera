"""Rhenite. Coupled teammate assignment at the +38 pause.

Model the mutually exclusive surviving trade across all living helpers.
The other heads cover any post-pause shot, early shot, dealt gun HP,
damage to the wound shooter, damage with survival, own loss, opponent
finish and safe finish. Only one friendly gun kill of this opponent
can occur, so divide finish mass among living players. First quiet
damage to this opponent has a separate competing head. Ties share one.
No observed future event conditions a held forecast. Team inputs only.
"""

import time

import numpy as np
import torch
from peridotgear16 import DEVICE, OUT, SEEDS, SPLITS, actors, load, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("coupled", "direct", "pooled", "peer", "old", "blind")
TEST = (
    "early",
    "frozen",
    "body",
    "quiet",
    "nostep",
    "nogun",
    "nohist",
    "noscreen",
    "flip",
    "solo",
    "winner",
    "unmasked",
    "onlystart",
    "late",
    "single",
)


def path(s, k):
    return OUT / f"rhenitegear-{s}-{k}-local.npz"


def labels(z):
    hit = z["hit"] <= 128
    alive = z["lost"] > 128
    end = z["finish"] <= 128
    when = np.where(z["quiet"], z["hit"], 999)
    lead = z["quiet"] & hit & (when == when.min(1, keepdims=True))
    owner = lead / lead.sum(1, keepdims=True).clip(1)
    assert end.sum(1).max() == 1
    assert np.all(~z["trade"] | (end & alive))
    return np.stack(
        [
            z["shot"] <= 128,
            z["shot"] <= 64,
            z["given"] <= 128,
            hit,
            hit & alive,
            ~alive,
            end,
            end & alive,
            z["trade"],
            owner,
        ],
        2,
    ).astype("f")


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.summary = w(64, 24)
        self.out = w(24, 10, 0.35)
        self.win = w(24, 8, 0.3)
        self.bias = nn.Parameter(torch.zeros(n, 1, 10, device=DEVICE))
        self.offset = tensor(np.array([1.7, 2.0, 2.7, 2.7], "f"))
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
        if self.key == "pooled":
            rate = (win[:, :, 4:] - self.offset).sigmoid()
            p = score.softmax(2) * rate[:, :, None] * permitted
        elif self.key == "direct":
            p = score.sigmoid()
        else:
            p = F.pad(score, (0, 0, 0, 1)).softmax(2)[:, :, :5]
        return torch.cat([raw[:, :, :, :6].sigmoid(), p], 3), win[:, :, 0], win[:, :, 1:4].log_softmax(-1)


def fit(x, live, helpful, quiet, y, win, delta, split, key, seed):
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
        return net(F.dropout(scaled, 0.22, net.training and key != "unmasked"), live[k], helpful[k], quiet[k])

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, value, netchange = forward(k)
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
        cost = (basic * (key != "single") + 0.45 * comp.sum(2) + 0.4 * change) * (key != "winner") + 0.55 * money
        cost.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(128, 1):
            law, value, change = forward(k)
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
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            assert p.shape == (len(z["r"]), 54) and p.min() >= 0 and p.max() <= 1
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
