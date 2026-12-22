"""Topaz. Two alternatives for assigning complete named chains.

Share the Pressure model and auxiliary tasks with Link. Both models
allocate a separate distribution for two ordered pairs and a single
null for every other observation. Flat scores these paths together.
Branch first predicts the chance of each opening matchup leading to
a named continuation, then scores the possible continuations within
it. The same interaction and casualty masks apply. These heads need
not agree with the auxiliary lead probabilities. Development only.
"""

import time

import numpy as np
import torch
from sapphirespan16 import Span
from topaznet16 import DEVICE, OUT, SEEDS, SPLITS, Ordered, fit, inputs, load, relation, targets, task, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("branch", "flat")
TEST = ()


def path(s, key):
    return OUT / f"topazfull-{s}-{key}-local.npz"


class Full(Ordered):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.adjust = nn.Parameter(torch.zeros(n, 1, 1, 1, device=DEVICE))
        self.route = nn.Parameter(torch.zeros(n, 1, 1, 4, device=DEVICE))
        self.kind = F.one_hot(self.valid.flatten().long(), 4).float()
        self.base = tensor(np.array([0.0, 1.5, 0.0, 0.0], "f"))

    def event(self, h, a, live, op):
        law = Span.event(self, h, a, live, op)
        n, m = live.shape[:2]
        y = (h @ self.pairing).reshape(n, m, 50, 18)
        q = y[..., 0].unsqueeze(-2) + 0.75 * self.repeat + 0.5 * (y[..., 2:10] @ y[..., 10:].transpose(-1, -2))
        bias = ((self.base + 4 * self.route) @ self.kind.T).view(n, 1, 50, 50)
        legal = op.unsqueeze(-1) & op.unsqueeze(-2) & (self.valid > 0)
        score = (q + bias).masked_fill(~legal, -1.0e4)
        initial = y[..., 1].unsqueeze(-1) + 4 * self.adjust
        if self.key == "flat":
            lp = F.pad((score + initial - 7.65).flatten(2), (0, 1)).log_softmax(-1)
        else:
            start = (initial.squeeze(-1) - 4.95).masked_fill(~legal.any(-1), -1.0e4)
            first = F.pad(start, (0, 1)).log_softmax(-1)
            paths = first[..., :50, None] + score.log_softmax(-1)
            lp = torch.cat([paths.flatten(2), first[..., 50:]], 2)
        return law, lp

    def loss(self, out, y, actor, hit, live, op):
        law, lp = out[0]
        loss = Span.loss(self, (law, *out[1:]), y, actor, hit[..., :1], live, op)
        _, first, second, _ = hit.unbind(-1)
        code = torch.where(second == 50, 2500, 50 * first + second)
        return loss - 2.5 * lp.gather(-1, code[..., None]).squeeze(-1).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, lp = out[0]
        return torch.cat([law.exp().flatten(2), out[-1].sigmoid()[..., None], lp[:, :, :2500].exp()], -1)


def run(models, tests, dest, model, build=inputs, make_task=task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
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
            assert pred.shape == (len(i), 3222) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :721].reshape(-1, 1, 721)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :720].reshape(-1, 3, 2, 5, 6, 4).sum((1, 5))
            live = z["live"][i].reshape(-1, 2, 5)
            assert not edges[~live].any()
            assert not (edges[:, :, :, :5] * ~live[:, ::-1, None, :]).any()
            pair = pred[:, 722:].reshape(-1, 50, 50)
            assert not pair[:, relation() == 0].any()
            assert pair.sum((1, 2)).max() < 1.00001
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred[:, :722], pair=pair)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Full)
