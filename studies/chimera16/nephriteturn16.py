"""Nephrite. Distinguish turning sharply from choosing a direction.

The mirror-symmetric base learns sharp-turn incidence, center, fire
and damage outcomes. A separate directional module fits yaw sign
on turns alone. No gradients feed back into the base. Compare with
a full-input branch as well as rotated, stale and missing cues.
No actual turn enters held forecasts. Development helpers only.
"""

import time

import numpy as np
import torch
from malachitechain16 import DEVICE, OUT, SEEDS, SPLITS, Net, features, labels, load, tensor
from malachitemirror16 import reflection
from torch import nn
from torch.nn import functional as F

MAIN = ("turn", "unsigned", "wrong", "condition")
TEST = ("old", "flip", "simple", "motion", "nostep", "noscreen", "plain", "reverse", "ally", "fixed")


def path(s, k):
    return OUT / f"nephriteturn-{s}-{k}-local.npz"


class Sign(nn.Module):
    def __init__(self, n, width):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(n, width, 24, device=DEVICE) / width**0.5)
        self.out = nn.Parameter(torch.randn(n, 24, 1, device=DEVICE) * 0.05)
        self.direct = nn.Parameter(torch.zeros(n, width, 1, device=DEVICE))

    def forward(self, h):
        return (F.silu(h @ self.embed) @ self.out + h @ self.direct).squeeze(-1)


def fit(x, y, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    w = w / w.sum(1, keepdim=True)
    sign = tensor(reflection(x.shape[1]))
    mean = (w @ x)[:, None] * (sign > 0)
    scale = ((w @ x.square())[:, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[1], key)
    orient = Sign(n, x.shape[1])
    opt = torch.optim.AdamW([*net.parameters(), *orient.parameters()], lr=0.0035, weight_decay=0.18, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (160, 96)) for a in tr]))

    def forward(k):
        h = ((x[k] - mean) * scale).clamp(-4, 4)
        m = h.shape[1]
        both = torch.cat([h, h * sign], 1)
        context = both if key == "condition" else F.pad(both[:, :, :-29], (0, 29))
        a, b, c, v = net(context)
        cue = orient(both)
        lean = (cue[:, :m] - cue[:, m:]) / 2
        if key == "fixed":
            lean = lean + 1.2 * h[:, :, -24]
        if key == "reverse" and not torch.is_grad_enabled():
            lean = -lean

        def sym(q):
            p, r = q.split(m, 1)
            return (0.5 * (p + torch.cat([r[:, :, :1], r[:, :, 2:], r[:, :, 1:2]], 2))).log_softmax(-1)

        raw = sym(a)
        size = raw[:, :, 1:].logsumexp(2)
        logits = torch.stack([raw[:, :, 0], size + F.logsigmoid(lean), size + F.logsigmoid(-lean)], 2)
        return logits, sym(b), sym(c.view(n, 2 * m, 3, 4, 7)).flatten(2, 3), (v[:, :m] + v[:, m:]) / 2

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
            x = features(z, key)
            if key == "ally":
                x[:, -29:] = 0
                x[:, -29] = z["motion"][:, 50]
            x = tensor(x)
            p = torch.stack([fit(x, y, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :84].sum(1), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], j=z["j"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
