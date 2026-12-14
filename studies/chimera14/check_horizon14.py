"""Audit horizon masks and overlap alignment on development rows only."""

import numpy as np
import torch
from features14 import ROOT, development
from horizon14 import labels
from joint14 import masked_loss, split


def main():
    d, h, _, _ = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    y = labels(d, h, np.arange(len(d)))
    take = (a[:, :, 0] >= 0) & (y[:, :, 4] >= 0)
    np.testing.assert_array_equal(a[:, :, 0][take], y[:, :, 4][take])
    assert (y[:, :, -1] >= 0).sum() >= take.sum() > 100000
    tr, te = split(d, 0)
    sub = labels(d, h, tr)
    np.testing.assert_array_equal(sub[tr], y[tr])
    assert (sub[te] == -1).all()
    assert (labels(d, h, tr[:1]) == -1).all()
    p = torch.zeros(1, 3, requires_grad=True)
    masked_loss(p, torch.tensor([[1.0, 0.0, -1.0]])).backward()
    torch.testing.assert_close(p.grad, torch.tensor([[-0.25, 0.25, 0.0]]))
    print("Verified movement labels", int(take.sum()), "and training isolation")


if __name__ == "__main__":
    main()
