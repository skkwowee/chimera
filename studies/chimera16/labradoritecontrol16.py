"""Labradorite. Joint site contests conditional on casualty counts.

Spectator graph. Integrate all count branches on held decisions.
For each site forecast neither, T only, CT only or both have living
players within 500 units. Other heads forecast live avengers and
the impact-time carrier's survival and site presence. A historical
carrier need not still have the bomb. Trade requires a gun kill of
a previous enemy killer during the horizon followed by survival.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, indices, tensor
from kyaniteplant16 import OUT, branches, features, load
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

MAIN = ("zone", "flat", "static", "learn", "direct")
TEST = (
    "missing",
    "rotate",
    "misplaced",
    "wrong",
    "silent",
    "physical",
    "older",
    "noaux",
    "stop",
    "prior",
    "swap",
    "reverse",
)


def path(s, k):
    return OUT / f"labradoritecontrol-{s}-{k}-local.npz"


def labels(z):
    live = z["holding"]

    def code(m):
        return m[:, :5].any(1).astype(int) + m[:, 5:].any(1) * 2

    visit = live[:, :, None] & z["occupied"]
    safe = z["ten_y"][:, :, 10]
    assert (safe <= live).all()
    carry = z["inventory"][:, :, 0] > 0
    assert carry.sum(1).max() <= 1 and not carry[:, 5:].any()
    return np.c_[
        code(visit[:, :, 0]), code(visit[:, :, 1]), code(safe), (live & carry).sum(1) + (visit[:, :, 0] & carry).sum(1)
    ]


def prior(z, key):
    n = len(z["r"])
    a, b = np.indices((6, 6)).reshape(2, -1)
    ct = z["side"][:, None].astype(bool)
    later = np.stack([np.where(ct, b, a), np.where(ct, a, b)], 2)
    now = z["ten_live"].reshape(n, 2, 5).sum(2)[:, None, :]
    ratio = np.minimum(later / now.clip(1), 1)
    site = z["location"]
    drift = site[:, :, 8:].clip(-60, 60)
    if key in ("stop", "static"):
        drift = 0 * drift
    if key == "prior":
        drift = (site[:, :, 6:8] - site[:, :, 8:]).clip(-60, 60)
    if key == "reverse":
        drift = -drift
    if key == "swap":
        drift = drift[np.arange(n)[:, None], indices(z["ten_live"])]
    prob = expit(((500 - site[:, :, 2:4] + 2 * drift) / 105).clip(-7, 6)) * z["ten_live"][:, :, None]
    blocks = []

    def law(t, c):
        return np.stack([(1 - t) * (1 - c), t * (1 - c), (1 - t) * c, t * c], 2)

    for j in range(2):
        players = prob[:, :, j].reshape(n, 2, 5)
        r = ratio if key != "flat" else np.ones_like(ratio) * 0.86
        some = 1 - (1 - r[:, :, :, None] * players[:, None]).prod(3)
        if key == "learn":
            some[:] = 0.3
        if key != "flat":
            some *= later > 0
        blocks.append(law(some[:, :, 0], some[:, :, 1]))
    trade = np.full(ratio.shape, 0.05)
    if key != "flat":
        trade *= (now > later).all(2)[:, :, None] & (later > 0)
    blocks.append(law(trade[:, :, 0], trade[:, :, 1]))
    carry = z["inventory"][:, :, 0].copy()
    if key == "rotate":
        carry = carry[np.arange(n)[:, None], indices(z["ten_live"])]
    p = (prob[:, :, 0] * carry).sum(1)[:, None]
    known = carry.any(1)[:, None]
    alive = ratio[:, :, 0] * known
    if key == "flat":
        alive = np.ones_like(alive) * 0.86 * known
    if key == "missing":
        p = 0.3
        alive = 0.65 * ratio[:, :, 0]
    if key == "learn":
        p = 0.3
    blocks.append(np.stack([1 - alive, alive * (1 - p), alive * p, alive * 0], 2))
    probability = np.stack(blocks, 2)
    if key == "zone":
        legal = probability[np.arange(n), z["end"]]
        assert (np.take_along_axis(legal, labels(z)[:, :, None], 2) > 0).all()
    return np.log(probability.clip(1.0e-12)).reshape(n, 36, 16).astype("f")


class Net(nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.embed = w(width, 32)
        self.mix = w(96, 24)
        self.head = w(96, 24)
        self.context = w(7, 24)
        self.out = w(24, 16, 0.25)
        self.aux = w(24, 3, 0.3)
        self.win = w(96, 1, 0.15)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 16, device=DEVICE))

    def forward(self, x, g, live, condition):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 10, 32)
        own, other = (g @ f).split(10, 2)
        h = F.silu(torch.cat([f, own, other], -1).flatten(1, 2) @ self.mix)
        aux = (h @ self.aux).view(n, m, 10, 3) - 1.8
        y = h.view(n, m, 2, 5, 24)
        w = live.view(n, m, 2, 5, 1)
        pooled = torch.cat([(y * w).sum(3) / 4, y.masked_fill(~w, -1e4).amax(3)], -1).flatten(2)
        win = (pooled @ self.win).squeeze(-1)
        bias = (condition.flatten(1, 2) @ self.context).view(n, m, -1, 24)
        state = F.silu((pooled @ self.head).unsqueeze(2) + bias)
        law = (state.flatten(1, 2) @ self.out).view(n, m, -1, 16) + 4 * self.bias
        return law, aux, win


def fit(x, g, live, y, code, end, bias, win, offset, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    row = torch.arange(n, device=DEVICE)[:, None]
    counts = tensor(branches() * (key not in ("flat", "direct")))

    def forward(k, q):
        law, aux, value = net(((x[k] - mean) * scale).clamp(-4, 4), g[k], live[k], q)
        return law, aux, value + offset[row, k]

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, aux, value = forward(k, counts[end[k]].unsqueeze(2))
        logits = (law.squeeze(2) + bias[k, end[k]]).view(n, -1, 4, 4)
        logp = logits.log_softmax(-1)
        loss = -logp.gather(-1, code[k].unsqueeze(-1)).squeeze(-1).mean(2)
        event = F.binary_cross_entropy_with_logits(aux, y[k], reduction="none")
        action = (event.sum(3) * live[k]).sum(2) / 8
        money = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        cost = loss * (key != "direct") + 0.3 * action * (key not in ("noaux", "direct")) + 0.25 * money
        cost.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            law, _, value = forward(k, counts[None, None].expand(*k.shape, 36, 7))
            preds.append(
                torch.cat(
                    [(law + bias[k]).view(n, -1, 36, 4, 4).softmax(-1).flatten(2), value.sigmoid()[..., None]], -1
                )
            )
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (tensor(z["ten_live"]), tensor(z["ten_y"][:, :, [2, 6, 9]].astype("f")), tensor(labels(z)), tensor(z["end"]))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            anchor = tensor(prior(z, key))
            p = (
                torch.stack(
                    [
                        fit(
                            *inputs,
                            *args,
                            anchor,
                            tensor(z["win"].astype("f")),
                            tensor(z["offset_" + s]),
                            split,
                            key,
                            seed,
                        )
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :576].reshape(-1, 144, 4).sum(2), 1, atol=2e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
