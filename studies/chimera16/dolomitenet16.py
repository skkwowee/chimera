"""Dolomite. Name the friendly participant in the next gun kill.

Competing hazards through one, 2.5 and five seconds. Forecast timing
and friendly identity, then which side gets the kill, then whether
the killer survives or is traded. Train on every qualifying pause
including nulls. Direct fits one softmax over the same 91 paths.
Parallel shares side and fate over time. Inputs add the public and
friendly economy ledger to Citrine's player observations. Ledger
uses only the public and own-team aggregate baseline repeated for
each living slot. A separate winner head trains a residual over
fold-specific ledger log odds. Winner fits only that head and its
encoder. No unseen opponent features or overlap across folds.
Primary strict summed Brier over 90 paths and null, Chain vs Direct.
"""

import time

import numpy as np
import torch
from citrinenet16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, dense, tensor
from citrinenet16 import features as original
from dolomitebank16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "direct", "parallel", "ledger", "motion", "winner")
TEST = (
    "wrong",
    "prior",
    "timing",
    "rotate",
    "team",
    "step",
    "gun",
    "backward",
    "control",
    "body",
    "solo",
    "player",
    "frozen",
)


def path(s, key):
    return OUT / f"dolomitenet-{s}-{key}-local.npz"


def features(z, key):
    x = original(z, key)
    y = np.broadcast_to(z["ledger"][:, None], (*x.shape[:2], z["ledger"].shape[1]))
    return np.concatenate([x * (key != "ledger"), y * (key != "player")], 2)


class Race(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        self.key = key
        self.state = w(width, 48)
        self.join = w(96, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.head = w(32, 27, 0.3)
        self.win = w(32, 1, 0.15)
        self.raw = nn.Parameter(torch.zeros(n, 1, 27, device=DEVICE))
        self.cost = tensor(np.array([-2.95, -2.7, -2.5], "f"))
        self.last = tensor(np.log(np.array([0.86, 0.136, 0.004], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        keep = live[..., None]

        def pool(a):
            return (a * keep).sum(2) / keep.sum(2).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.state).view(n, m, 5, 48)
        other = pool(a)[:, :, None].expand_as(a)
        h = F.silu(torch.cat([a, other * (self.key != "solo")], -1).flatten(1, 2) @ self.join + self.bias)
        win = (pool(h.view(n, m, 5, 32)) @ self.win).squeeze(-1)
        raw = (h @ self.head + 4 * self.raw).view(n, m, 5, 3, 9)
        first = (raw[..., 0] + self.cost).masked_fill(~live[..., None], -1.0e4)
        later = raw[..., 1:]
        if self.key == "parallel":
            later = later.mean(3, keepdim=True).expand_as(later)
        direction = later[..., :2]
        fate = later[..., 2:].view(n, m, 5, 3, 2, 3) + self.last
        if self.key == "direct":
            joint = first[..., None, None] + direction[..., None] + fate - 0.7
            return F.pad(joint.flatten(2), (0, 1)).log_softmax(-1), win
        score = F.pad(first.transpose(2, 3), (0, 1)).log_softmax(-1)
        none = score[..., 5]
        prior = F.pad(none[..., :-1].cumsum(-1), (1, 0))
        start = score[..., :5].transpose(2, 3) + prior[:, :, None]
        law = start[..., None, None] + direction.log_softmax(-1)[..., None] + fate.log_softmax(-1)
        return torch.cat([law.flatten(2), none.sum(2, keepdim=True)], -1), win


def fit(x, live, y, code, split, key, seed, offset, model=Race):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = model(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    row = torch.arange(n, device=DEVICE)[:, None]

    def forward(k):
        law, change = net(((x[k] - mean) * scale).clamp(-4, 4), live[k])
        return law, offset[row, k] + change

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, win = forward(k)
        ll = -law.gather(-1, code[k, None]).squeeze(-1)
        aux = F.binary_cross_entropy_with_logits(win, y[k], reduction="none")
        loss = (ll * (key != "winner") + 0.35 * aux * (key != "frozen")).mean(1).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            q, v = forward(k)
            preds.append(torch.cat([q.exp(), v.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run(models=MAIN, tests=TEST, model=Race, dest=path, build=features):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    code = z["code"]
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            pred = (
                torch.stack(
                    [
                        fit(x, tensor(live), y, tensor(code), split, key, seed, tensor(z["offset_" + s]), model)
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :91].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :90].reshape(-1, 5, 18)[~live].any()
            np.savez(dest(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
