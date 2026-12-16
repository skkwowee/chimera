"""Add the squared error of expected net exits to individual event supervision."""

import sys

import torch
from exitcurve15 import cost, train

MODES = ("moving", "direct", "total", "individual")


def aggregate(logits, t, mode):
    valid = t.sum(-1, keepdim=True)
    errors = (logits.softmax(-1) * valid - t).cumsum(-1)[:, :, :3]
    a = errors[:, :5].sum(1)
    b = errors[:, 5:].sum(1)
    return (a + b if mode == "total" else a - b).square().mean(1)


def objective(logits, t, w, mode):
    base = cost(logits, t, w, mode)
    if mode == "individual":
        return base
    return base + 0.1 * (w * aggregate(logits, t, mode)).mean()


def check():
    logits = torch.zeros((2, 10, 4))
    t = torch.zeros_like(logits)
    t[:, [0, 5], 0] = 1
    t[1, 5, 0] = 0
    t[1, 5, 3] = 1
    torch.testing.assert_close(aggregate(logits, t, "moving"), torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(aggregate(logits, t, "total"), torch.tensor([3.5 / 3, 0.5 / 3]))
    logits[:, 1:5, 2] = 20
    torch.testing.assert_close(aggregate(logits, t, "moving"), torch.tensor([0.0, 1.0]))


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("netcurve", MODES))
    elif "--compare" in sys.argv:
        from checkexitcurve15 import main

        main("netcurve", MODES)
    else:
        check()
        train(transfer, "--test" in sys.argv, MODES, "netcurve", objective)
