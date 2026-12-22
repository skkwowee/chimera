"""Zinnia. Can a possible helper survive long enough to respond?

Exploratory refits on the Timed architecture. Multiply odds of a
named follow-up by the modeled chance that this teammate avoided
gun death through the start of the predicted victim death bin.
No held survival or timing enters the features. Stop gradients
through this prior. Controls use negative log survival, a pooled
team adjustment, and risk through the end of the bin.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT, development
from torch.nn import functional as F
from xylianet16 import SEEDS, SPLITS, data, fit, inputs, labels, splits, tensor
from zinnianet16 import Reply, truth

MAIN = ("survive",)
TEST = ("opposite", "pooled", "end", "learn")


def path(s, key):
    return OUT / f"zinnialife-{s}-{key}-local.npz"


class Life(Reply):
    def forward(self, x, e, z, live, op, offset):
        main, death, follow = super().forward(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        law = death if self.key == "learn" else death.detach()
        risk = law.exp()[..., :20].reshape(n, m, 2, 5, 5, 4).sum(-2)
        if self.key == "pooled":
            cnt = live.view(n, m, 2, 5, 1).sum(-2, keepdim=True).clamp_min(1)
            risk = (risk.sum(-2, keepdim=True) / cnt).expand_as(risk)
        if self.key != "end":
            risk = F.pad(risk[..., :3], (1, 0))
        left = 1 - risk @ torch.ones(4, 4, device=risk.device).triu()
        delta = left.clamp(0.02, 1).log().transpose(-1, -2)
        if self.key == "opposite":
            delta = -delta
        term = delta.unsqueeze(3).expand(n, m, 2, 5, 4, 5).reshape(n, m, 10, 1, 4, 5)
        adj = term[..., None].expand(*term.shape, 2).flatten(-2)
        follow = (follow + F.pad(adj, (0, 1))).log_softmax(-1)
        return main, death, follow


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    v = truth(t, b)
    y, a, hit = labels(t, b, h)
    target = y, torch.cat([a, tensor(np.stack([v["mark"], v["role"]], -1))], -1), hit
    print("counts", np.bincount(v["role"].ravel()), flush=True)
    for s in (*SPLITS, "clean"):
        prior = tensor(u[s])
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = inputs(t, u, b, route, key)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, model_type=Life) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 1251) and np.isfinite(p).all()
            q = p[:, 541:].reshape(-1, 10, 71)
            live = t["live"]
            np.testing.assert_allclose(q[..., :21].sum(-1), live, atol=2.0e-6)
            assert not q[~live].any()
            pair = q[..., 21:].reshape(len(p), 10, 5, 5, 2)
            assert not pair[:, np.arange(10), :, np.arange(10) % 5].any()
            assert (q[..., 21:].sum(-1) <= 1.000002).all()
            if key != "flat":
                assert (pair.sum((-1, -2)) <= q[..., :20].reshape(len(p), 10, 5, 4).sum(-1) + 2.0e-6).all()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
