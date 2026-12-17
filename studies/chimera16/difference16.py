"""Train individual event probabilities to reproduce between-side count differences."""

import sys

import torch
from concept16 import Network as Network
from social16 import main
from timing16 import pack as pack

PROFILE = "difference"
MODES = ("person", "peer", "sides", "state", "sum", "winner")


def penalty(mode, p, y, valid):
    residual = (p[:, :, 2:].sigmoid() - y[:, :, 2:]) * valid[:, :, None]
    first, second = residual.reshape(-1, 2, 5, 2).sum(2).unbind(1)
    delta = (first - second).square()
    total = (first + second).square()
    if mode == "sum":
        loss = total
    elif mode == "sides":
        loss = first.square() + second.square()
    else:
        loss = delta
    return 0.15 * loss.mean(1)


def check():
    torch.manual_seed(209)
    p = torch.randn(32, 10, 4, requires_grad=True)
    y = torch.randint(0, 2, p.shape).float()
    mask = torch.rand(32, 10) > 0.3
    mask[0] = False
    d = penalty("person", p, y, mask)
    s = penalty("sum", p, y, mask)
    torch.testing.assert_close((d + s) / 2, penalty("sides", p, y, mask))
    torch.testing.assert_close(d, penalty("person", p.roll(5, 1), y.roll(5, 1), mask.roll(5, 1)))
    d.sum().backward()
    assert d[0] == 0 and p.grad[~mask].abs().sum() == 0 and p.grad[:, :, :2].abs().sum() == 0
    assert p.grad[:, :, 2:].abs().sum() > 0
    print("Verified decomposition, side symmetry and masked gradients")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
