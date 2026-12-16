"""Check outcome factorization and matched conditional-time control."""

import sys

import torch
from checkterritory15 import main
from winpath15 import MODES, cost


def check():
    torch.manual_seed(1515)
    a = torch.randn(16, 4, requires_grad=True)
    y = torch.arange(16) % 2
    aux = torch.arange(16) // 4 % 2
    known = torch.arange(16) > 2
    base = cost(a, y, aux, known, "zero")
    full = torch.nn.functional.cross_entropy(a, 2 * y + aux, reduction="none")
    joint = cost(a, y, aux, known, "route")
    torch.testing.assert_close(joint[known], (0.5 * base + 0.5 * full)[known])
    for mode in MODES:
        value = cost(a, y, aux, known, mode)
        torch.testing.assert_close(value[~known], base[~known])
        assert torch.isfinite(torch.autograd.grad(value.mean(), a)[0]).all()
    print("Conditional objectives and gradients verified")


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main("winpath", MODES)
