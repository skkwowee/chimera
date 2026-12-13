"""Require the ranking loss to ignore unlabeled players and other teams."""

import torch
from joint14 import teammate_loss


def main():
    p = torch.zeros(2, 10, 5, requires_grad=True)
    y = torch.full_like(p, -1.0)
    y[0, 0, 0] = 1
    y[0, 1, 0] = 0
    y[0, 5:, 0] = 1
    y[1, :, 1] = 0
    loss = teammate_loss(p, y)
    torch.testing.assert_close(loss, torch.log(torch.tensor(2.0)))
    loss.backward()
    assert p.grad.count_nonzero() == 2 and p.grad[0, 0, 0] < 0 and p.grad[0, 1, 0] > 0
    assert teammate_loss(p - p.grad, y) < loss
    assert teammate_loss(p, torch.full_like(y, -1.0)) == 0
    print("Pair direction, missing labels, team boundaries and empty batches passed")


if __name__ == "__main__":
    main()
