"""Ilmenite. Does the timing of joining a fight determine who responds?

Pool injury, +16 and +32 with event, team and map exclusions by
demo, scoring each clock separately. Every slot shares an encoder.
Estimate incidence of active, fresh half-second and fresh one-second
replies first. Assign each type to eligible helpers and predict finish,
trade and survival. Split uses anonymous sensory features only in the
name and outcome branch. Full includes them in the incidence branch.
Owner first picks a helper then a clock. Direct normalizes all 91
paths together. No scoring-time inputs from later clocks or labels.
"""

import time

import numpy as np
import torch
from garnetalert16 import OUT, load
from garnetalert16 import features as source
from garnetnet16 import BATCH, DEVICE, SEEDS, SPLITS, STEPS, tensor
from hematiteclock16 import encode
from torch import nn
from torch.nn import functional as F

MAIN = ("split", "full", "owner", "direct", "deaf", "single")
TEST = (
    "wrong",
    "prior",
    "timing",
    "team",
    "silent",
    "audio",
    "older",
    "step",
    "gun",
    "static",
    "solo",
    "winner",
    "rare",
)


def path(s, k):
    return OUT / f"ilmenitenet-{s}-{k}-local.npz"


def features(z, key):
    a = source(z, key)
    if key == "wrong":
        a[:, :, -18] = a[np.arange(len(a))[:, None], z["peer"], -18]
    return a


class Clock(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.key = key
        self.embed = w(width - 34, 40)
        self.sense = w(34, 40, 0.4)
        self.pair = w(80, 32)
        self.out = w(32, 10, 0.3)
        self.bias = nn.Parameter(torch.zeros(n, 1, 10, device=DEVICE))
        self.rate = w(80, 3, 0.2)
        self.win = w(80, 1, 0.2)
        self.intercept = nn.Parameter(torch.zeros(n, 1, 3, device=DEVICE))
        self.clock = tensor(np.log(np.array([0.11, 0.05, 0.05], "f")))
        self.prior = tensor(np.log(np.array([0.28, 0.12, 0.28, 0.03, 0.26, 0.03], "f")))

    def forward(self, x, live, quiet):
        n, m = x.shape[:2]

        def pool(u):
            return (u * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)

        body = x[..., :-34].flatten(1, 2) @ self.embed
        cues = x[..., -34:].flatten(1, 2) @ self.sense
        a = F.silu(body + cues).view(n, m, 5, 40)
        ctx = pool(a).unsqueeze(2).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "solo")], -1).flatten(1, 2) @ self.pair)
        raw = (h @ self.out + 4 * self.bias).view(n, m, 5, 10)
        common = a if self.key in ("full", "winner") else F.silu(body).view(n, m, 5, 40)
        team = torch.cat([pool(common), common.masked_fill(~live[..., None], -1e4).amax(2)], -1)
        win = (team @ self.win).squeeze(-1)
        eligible = torch.stack([live, quiet, quiet], -1)
        choice = raw[..., 0:1] + raw[..., 1:4]
        fate = raw[..., 4:] + self.prior

        def norm(a):
            return F.pad(a, (0, 1)).log_softmax(-1)

        if self.key == "direct":
            score = choice.masked_fill(~eligible, -1.0e4) - 3.65
            return norm((score[..., None] + fate[..., None, :]).flatten(2)), win
        if self.key == "owner":
            first = norm((raw[..., 0] - 2.65).masked_fill(~live, -1.0e4))
            timing = (raw[..., 1:4] + self.clock).masked_fill(~eligible, -1.0e4).log_softmax(-1)
            joint = first[..., :5, None] + timing
        else:
            first = norm((team @ self.rate + 4 * self.intercept + self.clock).masked_fill(~eligible.any(2), -1.0e4))
            slot = choice.masked_fill(~eligible, -1.0e4).log_softmax(2)
            joint = first[..., :3].unsqueeze(2) + slot
        law = joint[..., None] + fate.log_softmax(-1)[..., None, :]
        return torch.cat([law.flatten(2), first[..., -1:]], -1), win


def fit(x, live, quiet, y, code, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Clock(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4), live[k], quiet[k])

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, win = forward(k)
        ll = -law.gather(-1, code[k, None]).squeeze(-1)
        aux = F.binary_cross_entropy_with_logits(win, y[k], reduction="none")
        loss = ll * (key != "winner") + 0.35 * aux
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            law, win = forward(k)
            preds.append(torch.cat([law.exp(), win.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    quiet = z["live"] & (z["flags"][:, :, 1] == 0)
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        for key in choices:
            start = time.monotonic()
            split = (z["train_" + s] & ((z["age"] == 16) | (key != "single")), z["test_" + s])
            assert not (split[0] & split[1]).any()
            args = (
                tensor(features(z, key)),
                tensor(z["live"]),
                tensor(quiet),
                tensor(z["win"].astype("f")),
                tensor(encode(z, key == "rare")),
            )
            p = torch.stack([fit(*args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :91].sum(1), 1, atol=2e-6)
            q = p[:, :90].reshape(-1, 5, 3, 6)
            assert not q[~z["live"]].any() and not q[:, :, 1:][~quiet].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], age=z["age"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
