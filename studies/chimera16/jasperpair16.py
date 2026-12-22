"""Jasper. Exact joint death probabilities for spectator review.

Enumerate every subset of ten slots, masking casualties already
dead at the clock. Learn unary logits and symmetric interactions
using the same encoder as the first-loss study. Compare exact-set
likelihood to a unary model with identical actor supervision.
Store death marginals, count probabilities, win head, potentials
and log partition by seed. No future labels enter any potential.
"""

import time

import numpy as np
import torch
from ilmenitecross16 import features as cross
from ilmeniteten16 import BATCH, DEVICE, OUT, SEEDS, SPLITS, STEPS, features, load, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("pair", "unary", "cross", "blind")
TEST = ("shuffle", "mean", "frozen", "wrong", "silent", "alone", "noaux", "edge", "latent", "wall")


def path(s, k):
    return OUT / f"jasperpair-{s}-{k}-local.npz"


def basis():
    d = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype("f")
    joint = d[:, :, None] * d[:, None, :]
    counts = (6 * d[:, :5].sum(1) + d[:, 5:].sum(1)).astype(int)
    return np.c_[d, joint.reshape(-1, 100)], np.c_[d, np.eye(36, dtype="f")[counts]]


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 32)
        self.final = w(32, 12, 0.2)
        self.win = w(64, 1, 0.2)
        self.bias = nn.Parameter(torch.zeros(n, 1, 12, device=DEVICE))
        self.prior = tensor(np.array([-3, -2.4, -1.8, -1, -0.5, -2, -1.4, -1.95, -2.1, -4, -4, -1.8], "f"))
        self.key = key
        self.open = w(32, 1, 0.2)
        self.diagonal = tensor(np.eye(10, dtype=bool))
        self.q = w(32, 8, 0.3)
        self.k = w(32, 8, 0.3)
        self.pair = nn.Parameter(torch.zeros(n, 1, 1, 1, 3, device=DEVICE))
        self.side = tensor((np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5).astype("f"))

    def forward(self, x, graph, live, ally):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        a, b = (graph @ f).split(10, 2)
        h = F.silu(torch.cat([f, a, b], -1).flatten(1, 2) @ self.mix)
        logits = (h @ self.final + self.prior + 4 * self.bias).view(n, m, 10, 12)

        def pool(mask):
            return (h.view(n, m, 10, 32) * mask[..., None]).sum(2) / 4

        win = torch.cat([pool(live & ally), pool(live & ~ally)], -1) @ self.win
        lead = (h @ self.open).view(n, m, 10) - 2.25
        joint = (h @ self.q).view(n, m, 10, 8) @ (h @ self.k).view(n, m, 10, 8).transpose(2, 3) / 8**0.5
        edge = graph[:, :, :10] - graph[:, :, 10:]
        extra = self.pair[..., 0] * self.side + self.pair[..., 1] * edge + self.pair[..., 2] * edge.transpose(2, 3)
        pair = joint * (self.key not in ("unary", "edge")) + 4 * extra * (self.key not in ("unary", "latent"))
        pair = (pair + pair.transpose(2, 3)) * 0.25
        pair = pair.masked_fill(self.diagonal, 0).clamp(-1.5, 1.5)
        return logits, win.squeeze(-1), torch.cat([lead, pair.flatten(2)], -1)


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

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25], "f")
    states, terms = map(tensor, basis())
    invalid = (~live).float() @ states[:, :10].T > 0
    weight = tensor(weights)

    def law(k, energy):
        raw = energy.flatten(0, 1) @ states.T
        return raw.view(n, k.shape[1], -1).masked_fill(invalid[k], -1.0e5)

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, energy = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        cost = ((role * weight).sum(-1) * live[k]).sum(2) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        logp = law(k, energy).log_softmax(-1)
        ll = -logp.gather(-1, branch[k, None]).squeeze(-1)
        loss = ll + (0.9 * cost + 0.35 * aux) * (key != "noaux")
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, energy = forward(k)
            raw = law(k, energy)
            norm = raw.logsumexp(-1, keepdim=True)
            moment = (raw.softmax(-1).flatten(0, 1) @ terms).view(n, k.shape[1], 46)
            preds.append(torch.cat([moment, value.sigmoid()[..., None], energy, norm], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    code = z["ten_y"][:, :, 2].astype(int) @ (1 << np.arange(10))
    np.testing.assert_array_equal(basis()[0][code, :10], z["ten_y"][:, :, 2])
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = (cross if key == "cross" else features)(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, tensor(code), split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :, 10:46].sum(2), 1.0, atol=1.0e-4)
            assert not p[:, :, :10][:, ~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
