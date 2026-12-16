"""Contrast full-roster direction across rounds with identical sampled rows for controls."""

import numpy as np
import torch
from proxy15 import main
from rotations15 import FRESH
from swing15 import DEST
from torch.nn import functional as F

MODES = ("sign", "point", "random", "matched", "weak", "neutral")


def pairs(d, h, y, tr):
    full = (h[tr, -1, :, 5] > 0).all(1)
    a = tr[full & (y[tr] == 2)]
    b = tr[full & (y[tr] == 0)]

    def equal(values):
        return values[a, None] == values[b]

    dt = np.abs(d.seconds.to_numpy()[a, None] - d.seconds.to_numpy()[b])
    valid = (
        equal(d.groupby(["series", "demo"], dropna=False).ngroup().to_numpy())
        & ~equal(d["round"].to_numpy())
        & equal(h[:, -1, 0, 13])
        & (dt <= 15)
    )
    i, j = np.nonzero(valid)
    assert len(i) > 0
    return np.stack([a[i], b[j]], 1)


def builder(d, h, y, tr, fold):
    ids = tr.cpu().numpy()
    p = pairs(d, h, y, ids)
    assert np.isin(p, ids).all() and (y[p] == [2, 0]).all()
    print("contrast fold, pairs, unique windows", fold, len(p), len(np.unique(p)))
    idx = torch.tensor(p, device=tr.device)

    def contrast(forward, mode, generator, n):
        selected = idx[torch.randint(len(idx), (max(1, n // 2),), device=tr.device, generator=generator)]
        pos, neg = forward(selected.flatten()).reshape(-1, 2).unbind(1)
        if mode == "point":
            return 0.125 * (F.softplus(-pos) + F.softplus(neg)).mean()
        if mode == "random":
            neg = neg.roll(1)
        margin = pos - neg
        if mode == "neutral":
            return 0.25 * F.binary_cross_entropy_with_logits(margin, torch.full_like(margin, 0.5))
        return (0.05 if mode == "weak" else 0.25) * F.softplus(-margin).mean()

    return contrast


if __name__ == "__main__":
    main("roundrank", FRESH, MODES, contrast_builder=builder)
    np.testing.assert_allclose(
        np.load(DEST / "roundrank-sign.npy"), np.load(DEST / "proxyroles-sign.npy"), rtol=0, atol=1e-6
    )
