"""Axinite. Prevent private reports leaking through team pooling.

Use independent action logits for each candidate. Cross-player
messages are limited to health, equipment, status, observed poses
relative to the wound and public numbers. No estimated screen,
activity bins, sound or source estimates travel through that layer.
The individual encoder separately receives that player's own
through-clock history plus only the specified remote reports.
The aggregate win and balance outputs still use all viewpoints.
No verified perception or causal interpretation.
"""

import time

import numpy as np
import torch
from axinitebank16 import CACHE, load
from selenitegear16 import SEEDS, SPLITS, labels, material, offset, tensor
from selenitegear16 import Net as Parent
from torch.nn import functional as F
from zirconolitegear16 import actors

MAIN = ("buffer", "personal", "instant", "last", "late", "injury")
TEST = (
    "rotate",
    "thin",
    "delay8",
    "drop",
    "fixed",
    "reverse",
    "quiet",
    "noscreen",
    "nostep",
    "nogun",
    "body",
    "context",
    "alone",
    "blind",
    "none",
    "winner",
)


def path(s, k):
    return CACHE / f"axinitegear-{s}-{k}-local.npz"


class Net(Parent):
    def forward(self, x, live, helpful, quiet):
        n, m = x.shape[:2]

        def pool(v):
            return (v * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 5, 32)
        visible = F.silu(x[:, :, :, :30].flatten(1, 2) @ self.embed[:, :30]).view(n, m, 5, 32)
        ctx = pool(a if self.key == "context" else visible).unsqueeze(2).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "alone")], 3).flatten(1, 2) @ self.summary)
        win = pool(h.view(n, m, 5, 24)) @ self.win
        raw = (h @ self.out + self.prior + 4 * self.bias).view(n, m, 5, 10)
        valid = torch.stack([live, live, helpful, quiet], 3)
        p = raw[:, :, :, 6:].masked_fill(~valid, -1.0e4).sigmoid()
        return torch.cat([raw[:, :, :, :6].sigmoid(), p], 3), win[:, :, 0], win[:, :, 1:4].log_softmax(-1)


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
        comp = bce[:, :, :, 6:].sum(2)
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
    z["beam_pooled"] = z["beam_buffer"]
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
