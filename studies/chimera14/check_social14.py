"""Synthetic replay tests for time ordering, dead-player masks and roster symmetry."""

import torch
from joint14 import Joint
from social14 import interactions


def main():
    torch.manual_seed(14)
    x = torch.randn(5, 17, 10, 35)
    x[..., 14] = 1
    x[:, 8:, 3, 14] = 0
    g = interactions(x)
    assert g.shape == (5, 17, 10, 19)
    torch.testing.assert_close(g[:, :9], interactions(x[:, :9]))
    assert not g[:, 8:, 3].count_nonzero()
    altered = x.clone()
    altered[:, 8:, 3, :14] = 100
    torch.testing.assert_close(g, interactions(altered))
    order = [4, 2, 1, 0, 3, 7, 8, 6, 9, 5]
    torch.testing.assert_close(g[:, :, order], interactions(x[:, :, order]))
    z = torch.cat([x, g], -1)
    c = torch.randn(5, 39)
    live = x[:, -1, :, 14].bool()
    for kind in ("joint", "condition", "pool", "intent", "intentPool", "early", "earlyPool"):
        net = Joint(kind, z.shape[-1]).eval()
        for n in [1, 5, 17]:
            a, p = net(c, z[:, -n:], live)
            b, q = net(c, z[:, -n:, order], live[:, order])
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(p[:, order], q)
    print("Causality, masking and within-team permutation checks passed")


if __name__ == "__main__":
    main()
