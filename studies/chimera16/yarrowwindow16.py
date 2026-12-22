"""Yarrow. Can a predicted screen improve the next contact forecast?

Replace left/right turn with a forecast of the most aligned
opponent on a possible screen half a second after decision. Prefer
outgoing to incoming-only and include neither. For each of 11
possibilities learn a logit shift by which side deals damage and
whether the same opponent is involved. Sum over the 11 alternatives
before evaluation. Separate uses identical sight supervision but no
logit shifts. Both use only the updated state for inference, with
the same kill-time route and equipment information as Pivot. The
joint link score also requires the forecast future opponent and the
first damage opponent to agree, with the screen direction specified.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from yarroweye16 import WINDOW
from yarrownet16 import DEVICE, OUT, SEEDS, SPLITS, K, Reaction, V, fit, inputs, labels, load, targets, tensor

MAIN = ("window", "separate")
TEST = ()


def path(s, key):
    return OUT / f"yarrowwindow-{s}-{key}-local.npz"


def make_task(z, v, t):
    y, _, hp = labels(z, v, t)
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        look = f["target"]
    return y, tensor(look), hp


class Window(Reaction):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.screen = nn.Parameter(torch.randn(n, 32, 2, device=DEVICE) * 0.055)
        self.delta = nn.Parameter(torch.zeros(n, 10, device=DEVICE))
        view = np.arange(11)[:, None]
        hit = np.arange(10)
        row = np.where(view == 10, 4, view // 5 * 2 + (view % 5 == hit % 5))
        self.link = tensor((row * 2 + hit // 5).flatten())
        self.match = tensor(((view[:10] % 5 == hit % 5) * 1.0).astype("f"))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 10, 5, 2, 2, 8).permute(0, 1, 2, 4, 5, 3, 6)
        mask = ~op.view(n, m, 10, 1, 1, 5)
        start = (raw[..., 0] - 3.7).masked_fill(mask, -1.0e4).flatten(-2)
        fate = (raw[..., 1:] + self.last).log_softmax(-1).flatten(4, 5)
        sight = (h @ self.screen).view(n, m, 10, 5, 2).transpose(-2, -1)
        eye = F.pad((sight - 4.0).masked_fill(mask.squeeze(3), -1.0e4).flatten(-2), (0, 1)).log_softmax(-1)
        early = F.pad(start[..., 0, :], (0, 1)).log_softmax(-1)
        change = self.delta.index_select(1, self.link).view(n, 1, 1, 11, 10)
        return early, start[..., 1, :], change * (12 if self.key == "window" else 0), eye, fate, core[2]

    def loss(self, out, y, actor, hit, live, op):
        early, base, change, eye, fate, value = out

        def pick(q, j):
            return q.gather(-1, j[..., None]).squeeze(-1)

        index = actor[..., None, None].expand(*actor.shape, 1, 10)
        shift = change.expand(*live.shape, 11, 10).gather(3, index).squeeze(3)
        cond = F.pad(base + shift, (0, 1)).log_softmax(-1)
        lp = pick(early, (hit // 7).clamp_max(10))
        lp = lp + (hit >= 70) * (pick(eye, actor) + pick(cond, (hit // 7 - 10).clamp_min(0)))
        lp = lp + (hit < 140) * pick(fate.flatten(3), hit.clamp_max(139))
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return ((-lp * live).sum(2) + 0.4 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        early, base, change, eye, fate, value = out
        later = F.pad(base[..., None, :] + change, (0, 1)).softmax(-1)
        eye = (early[..., 10:] + eye).exp()
        joint = eye[..., None] * later
        same = (joint[..., :10, :10] * self.match).sum(-1)
        margin = joint.sum(-2)
        head = early[..., :10, None].exp() * fate[..., 0, :, :].exp()
        tail = margin[..., :10, None] * fate[..., 1, :, :].exp()
        law = torch.cat([head.flatten(-2), tail.flatten(-2), margin[..., 10:], eye, same], -1)
        return torch.cat([law.flatten(2), value.sigmoid()[..., None]], -1)


def run(models, tests, dest, model, build=inputs, build_labels=make_task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = build_labels(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 1621) and pred.min() >= 0 and np.isfinite(pred).all()
            combined = pred[:, :1620].reshape(-1, 10, 162)
            p = combined[:, :, :141]
            np.testing.assert_allclose(combined[:, :, 141:152].sum(2), p[:, :, 70:].sum(2), atol=2.0e-6)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :140].reshape(-1, 10, 2, 2, 5, 7).sum((2, 3, 5)).reshape(-1, 50)
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Window)
