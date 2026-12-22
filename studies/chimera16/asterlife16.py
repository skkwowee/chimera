"""Aster. Distinguish a helper's other threats from the original killer.

End discounts both roles by the prospective responder's own survival
through each victim death bin, replicating Zinnia. Rival exempts gun
deaths to the target killer, who may be the one to kill both. Split
also softly favors a repeat for helpers forecast to die to that killer
in this or the next bin. Compare strict named Brier, Rival vs End,
on live bystanders, then assess transfer. Other contrasts exploratory.
These are model probabilities at impact, never known future events.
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

MAIN = ("end", "rival", "split")
TEST = ("nosound", "old", "team", "wrong", "twice", "pooled")


def path(s, key):
    return OUT / f"asterlife-{s}-{key}-local.npz"


class Life(Reply):
    def forward(self, x, e, z, live, op, offset):
        main, death, follow = super().forward(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        death_by = death.detach().exp()[..., :20].reshape(n, m, 2, 5, 5, 4)
        tri = torch.ones(4, 4, device=death.device).triu()
        risk = death_by.sum(-2)
        if self.key == "pooled":
            cnt = live.view(n, m, 2, 5, 1).sum(-2, keepdim=True).clamp_min(1)
            risk = (risk.sum(-2, keepdim=True) / cnt).expand_as(risk)
        if self.key == "end":
            term = (1 - risk @ tri).clamp(0.02, 1).log().transpose(-1, -2)
            prior = term.unsqueeze(3).expand(n, m, 2, 5, 4, 5).reshape(n, m, 10, 1, 4, 5)
            adj = prior[..., None].expand(*prior.shape, 2).flatten(-2)
        else:
            rival = (risk.unsqueeze(-2) - death_by).clamp_min(0)
            factor = (1 - rival @ tri).clamp(0.02, 1).log()
            if self.key == "twice":
                factor = 2 * factor
            window = death_by + F.pad(death_by[..., 1:], (0, 1))
            bonus = torch.log1p(4 * window) if self.key == "split" else 0
            term = torch.stack([factor + bonus, factor], -1).permute(0, 1, 2, 4, 5, 3, 6)
            adj = term.unsqueeze(3).expand(n, m, 2, 5, 5, 4, 5, 2).reshape(n, m, 10, 5, 4, 10)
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
            if key == "end" and s == "strict":
                with np.load(OUT / "zinnialife-strict-end-local.npz") as f:
                    np.testing.assert_array_equal(p, f["pred"])
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
