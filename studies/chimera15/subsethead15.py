"""Train a shared encoder to identify the changed subset given each side's count."""

import sys

import numpy as np
import torch
from proxy15 import main
from rotations15 import FRESH
from shareloss15 import Share
from subsetmass15 import MASK
from swing15 import DEST

MODES = ("sign", "uniform", "weak", *(f"share{k}" for k in range(5)))


class Subset(Share):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("patterns", torch.tensor(MASK, dtype=torch.float32))

    def penalty(self, target, mode):
        return self.primary_penalty(target, mode)

    def primary_penalty(self, target, mode):
        if mode == "sign":
            return 0.0
        score = self.share(self.hidden).reshape(-1, 2, 5)
        count = target.sum(-1, keepdim=True)
        valid = (count > 0) & (count < 5)
        q = target.roll(int(mode[-1]), -1) if mode.startswith("share") else target
        if mode == "uniform":
            q = count.expand_as(q) / 5
        logits = score @ self.patterns.T
        logits = logits.masked_fill(self.patterns.sum(-1) != count, -torch.inf)
        loss = logits.logsumexp(-1, keepdim=True) - (q * score).sum(-1, keepdim=True)
        scale = 0.025 if mode == "weak" else 0.1
        return scale * (loss * valid).sum() / valid.sum().clamp_min(1)


def labels(h, idx, full, eligible):
    rows = np.flatnonzero((idx >= 0) & full)
    out = np.zeros((len(h), 2, 5), np.float32)
    out[rows] = (h[idx[rows], -1, :, 5] == 0).reshape(-1, 2, 5)
    return out


def check():
    model = Subset(76, 55, 17, True, mode="teams")
    model.hidden = torch.zeros(1, 10, 64)
    target = torch.tensor([[[1.0, 0, 0, 0, 0], [1.0, 1, 0, 0, 0]]])
    a = model.penalty(target, "share0")
    np.testing.assert_allclose(a.item(), 0.05 * np.log(50), atol=1e-6)
    assert model.penalty(target * 0, "share0") == 0
    z = torch.randn(1, 2, 5, 64)
    model.hidden = z.flatten(1, 2)
    a = model.penalty(target, "share0")
    for k in range(1, 5):
        model.hidden = z.roll(k, 2).flatten(1, 2)
        torch.testing.assert_close(a, model.penalty(target, f"share{k}"))
    print("Subset likelihood checks passed")


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main("subsethead", FRESH, MODES, player_task=(Subset, labels))
        np.testing.assert_allclose(
            np.load(DEST / "subsethead-sign.npy"), np.load(DEST / "proxyroles-sign.npy"), rtol=0, atol=1e-6
        )
