"""Verify movement likelihood by summing the joint distribution on a tiny roster."""

from itertools import product

import torch
from evidence15 import check, movement


def exact():
    torch.manual_seed(18)
    prior = torch.randn(1, 4, dtype=torch.float64).log_softmax(1)
    p = torch.randn(1, 4, 10, 5, dtype=torch.float64).log_softmax(-1)
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[0, [0, 1, 5]] = True
    states = torch.full((1, 10), -1)
    states[0, 0] = 2
    expected = torch.zeros(3, 2, dtype=torch.float64)
    for i, j, k in product(range(5), repeat=3):
        if not i:
            continue
        event = 1 + int(k == 0) - int(j == 0)
        mass = (prior + p[:, :, 0, i] + p[:, :, 1, j] + p[:, :, 5, k]).exp().sum()
        expected[event, 0] += mass
        if i == 2:
            expected[event, 1] += mass
    for y, (total, correct) in enumerate(expected):
        for mode in ("joint", "detached", "marginal"):
            actual = movement((None, prior, p), valid, torch.tensor([y]), states, mode)
            ratio = correct / total if mode != "marginal" else expected[:, 1].sum() / expected[:, 0].sum()
            torch.testing.assert_close(actual[0], -ratio.log(), rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    check()
    exact()
    print("Exact conditional movement, symmetry, masking and gradient checks passed.")
