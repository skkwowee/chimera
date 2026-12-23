"""Distinguish live shooters from nominal hazards in the training objective."""

import os

import numpy as np
from crocoiteeuclasenovanet16 import SEEDS, SPLITS, design, fit, inputs, torch
from crocoiteeuclaseopalinelaw16 import path

MODES = ("loglive", "logsolo", "logpeer", "logtime")


def survival(rate, weights):
    return torch.exp(-(rate * weights).sum(-2).cumsum(-1))


def objective(b, mode):
    device = "cuda"
    lag = torch.as_tensor(b["lag"], device=device)
    ends = torch.arange(32, 129, 32, device=device)
    truth = ((lag[..., None] > 0) & (lag[..., None] <= ends)).float()
    i = torch.arange(10, device=device)[:, None]
    j = (1 - i // 5) * 5 + torch.arange(5, device=device)

    def loss(idx, lograte, order, first, tie):
        rate = lograte.exp()
        raw = survival(rate, 1.0)
        if mode == "logsolo":
            pred = raw
        else:
            prev = raw
            for _ in range(2):
                at = torch.cat([torch.ones_like(prev[..., :1]), prev[..., :-1]], -1)
                midpoint = (prev * at).clamp_min(1e-16).sqrt()
                if mode == "logpeer":
                    midpoint = midpoint.reshape(*idx.shape, 2, 5, 4).roll(1, -2).reshape(*idx.shape, 10, 4)
                weights = midpoint[:, :, j, :]

                prev = survival(rate, weights)
            pred = prev
        y = truth[idx]
        pred = pred.clamp(1e-6, 1 - 1e-6)
        cost = -(1 - y) * pred.log() - y * torch.log1p(-pred)
        if mode == "logtime":
            return 0.25 * cost.sum()
        return cost[..., -1].sum()

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    mode = os.environ.get("OPALINE", "loglive")
    assert mode in MODES
    b["x"] = design(b, "base")
    out = {}
    for split in SPLITS:
        draws = []
        for seed in SEEDS:
            v, _, _ = fit(b, split, "ordered", seed, supplement=objective(b, mode))
            draws.append(v)
            print(mode, split, seed, torch.cuda.max_memory_allocated())
        out[split] = np.mean(draws, axis=0)
    np.savez(path(mode), **out)


if __name__ == "__main__":
    main()
