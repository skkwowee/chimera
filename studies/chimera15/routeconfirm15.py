"""Fresh seed replication of the fixed +0.5 individual route adjustment."""

import torch
from substitute15 import alter, run

SEEDS = (104015, 105015, 106015, 107015, 108015, 109015)
MODES = ("routes", "team", "opponent", "nearest", "mean", "older", "recent", "reverse", "lag")


def perturb(x, mode):
    a = x.clone()
    cols = {"team": [31, 32], "opponent": [33, 34], "nearest": [31, 33], "mean": [32, 34]}
    if mode in cols:
        a[:, :-1, :, cols[mode]] = x[:, -1:, :, cols[mode]]
    elif mode == "older":
        a[:, :12, :, 31:35] = x[:, 12:13, :, 31:35]
    elif mode == "recent":
        a[:, 12:16, :, 31:35] = x[:, 16:, :, 31:35]
    elif mode == "reverse":
        a[:, :16, :, 31:35] = x[:, :16, :, 31:35].flip(1)
    elif mode == "lag":
        a[:, 1:16, :, 31:35] = x[:, :15, :, 31:35]
    elif mode == "routes":
        a = alter(x, mode)
    else:
        raise ValueError(mode)
    torch.testing.assert_close(a[:, -1], x[:, -1])
    return a


if __name__ == "__main__":
    run("routeconfirm", SEEDS, MODES, perturb, True)
