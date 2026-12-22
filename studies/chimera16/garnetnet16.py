"""Garnet. Predict who responds to a wound using 40 hypothetical lanes.

Training gathers the observed cell only within a training minibatch.
Inference marginalizes over every possible cell. Primary strict +16
helper summed Brier for Grid versus Plain. Plain retains auxiliary cell
supervision but drops conditioning. Base drops both. Direct uses one
softmax. Mirror reflects probes. Swap changes helper access. Static
removes only the updated victim body block. Pool all three clocks.
"""

import time

import numpy as np
import torch
from citrinenet16 import DEVICE, SEEDS, tensor
from garnetbank16 import OUT, SPLITS, load
from torch import nn
from torch.nn import functional as F

MAIN = ("grid", "plain", "base", "direct")
TEST = ("mirror", "swap", "prior", "static", "solo", "winner")
BATCH = 64
STEPS = 144


def path(s, k):
    return OUT / f"garnetnet-{s}-{k}-local.npz"


def features(z, key):
    team = z["team"].copy()
    if key == "static":
        team[:, -22:-1] = 0
    geometry = z["profile"]
    team = np.c_[team, geometry[:, :, 0], geometry[:, :, 1].reshape(-1, 10, 4).mean(2)]
    actor = np.concatenate([z["actor"], z["prior"] * (key != "prior")], 2)
    return np.concatenate([actor, np.broadcast_to(team[:, None], (*actor.shape[:2], team.shape[1]))], 2)


class Net(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * k / a**0.5)

        self.key = key
        self.embed = w(width, 48)
        self.pair = w(96, 32)
        self.out = w(32, 10, 0.3)
        self.cell = w(32, 40, 0.3)
        self.win = w(32, 1, 0.15)
        self.projection = w(12, 10, 0.2)
        self.offset = nn.Parameter(torch.zeros(n, 1, 40, device=DEVICE))
        self.bias = nn.Parameter(torch.zeros(n, 1, 10, device=DEVICE))
        self.prior = tensor(np.log(np.array([0.28, 0.12, 0.28, 0.03, 0.26, 0.03], "f")))
        self.base = tensor(np.repeat(np.array([-3, -2, -1, -0.4, -0.2, 0, -0.2, -0.4, -1, -2], "f"), 4))

    def forward(self, x, live, panels):
        n, m = x.shape[:2]

        def pool(u):
            return (u * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.embed).view(n, m, 5, 48)
        ctx = pool(a).unsqueeze(2).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "solo")], -1).flatten(1, 2) @ self.pair)
        summary = pool(h.view(n, m, 5, 32))
        origin = (summary @ self.cell + self.base + 4 * self.offset).log_softmax(-1)
        win = (summary @ self.win).squeeze(-1)
        p = panels.shape[3]
        shift = (panels.flatten(1, 3) @ self.projection).view(n, m, 5, p, 10)
        raw = (h @ self.out + 4 * self.bias).view(n, m, 5, 1, 10)
        raw = raw + shift * (self.key not in ("direct", "plain", "base", "winner"))
        onset = (raw[..., 0] - 2.65).masked_fill(~live[..., None], -1.0e4)
        clock = raw[..., 1:4]
        fate = raw[..., 4:] + self.prior
        if self.key == "direct":
            joint = onset[..., None, None] + clock[..., None] + fate[..., None, :] - 1.0
            law = F.pad(joint.transpose(2, 3).flatten(3), (0, 1)).log_softmax(-1)
        else:
            first = F.pad(onset.transpose(2, 3), (0, 1)).log_softmax(-1)
            later = clock.log_softmax(-1)[..., None] + fate.log_softmax(-1)[..., None, :]
            joint = first[..., :5, None, None] + later.transpose(2, 3)
            law = torch.cat([joint.flatten(3), first[..., 5:]], -1)
        return law, origin, win


def fit(x, live, panels, y, code, label, split, key, seed):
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

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        chosen = panels[k, :, label[k]].unsqueeze(3)
        law, cell, win = net(((x[k] - mean) * scale).clamp(-4, 4), live[k], chosen)
        ll = -law.squeeze(2).gather(-1, code[k, None]).squeeze(-1)
        loc = -cell.gather(-1, label[k, None]).squeeze(-1)
        aux = F.binary_cross_entropy_with_logits(win, y[k], reduction="none")
        loss = ll * (key != "winner") + 0.35 * aux + 0.20 * loc * (key not in ("base", "direct", "winner"))
        loss.mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(24, 1):
            law, origin, win = net(((x[k] - mean) * scale).clamp(-4, 4), live[k], panels[k])
            p = origin.exp()
            full = (p[..., None] * law.exp()).sum(2)
            preds.append(torch.cat([full, win.sigmoid()[..., None], p], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run(main=MAIN, tests=TEST, source=load, build=features, dest=path):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = source()
    for s, choices in [(s, main) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            panels = z["panels"]
            if key == "swap":
                panels = panels[np.arange(len(x))[:, None], z["peer"]]
            if key == "mirror":
                mirror = ((-np.arange(10)) % 10)[:, None] * 4 + np.arange(4)
                panels = panels[:, :, mirror.ravel()]
            args = [
                tensor(z["live"]),
                tensor(panels),
                tensor(z["win"].astype("f")),
                tensor(z["code"]),
                tensor(z["label"]),
            ]
            pred = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :91].sum(1), 1.0, atol=2.0e-6)
            np.testing.assert_allclose(pred[:, 92:].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :90].reshape(-1, 5, 18)[~z["live"]].any()
            np.savez(dest(s, key), r=z["r"], tick=z["tick"], v=z["v"], age=z["age"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
