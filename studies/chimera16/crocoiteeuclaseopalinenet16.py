"""Distinguish live shooters from nominal hazards in the training objective."""

import os

import numpy as np
from crocoiteeuclasenovanet16 import SEEDS, SPLITS, design, fit, inputs, torch
from crocoiteeuclaseopalinelaw16 import path

MODES = ("solo", "active", "gradient", "clock", "shuffle", "margin", "joint")


def survival(rate, weights):
    return torch.exp(-(rate * weights).sum(-2).cumsum(-1))


def objective(b, mode):
    device = "cuda"
    lag = torch.as_tensor(b["lag"], device=device)
    ends = torch.arange(32, 129, 32, device=device)
    truth = ((lag[..., None] > 0) & (lag[..., None] <= ends)).float()
    i = torch.arange(10, device=device)[:, None]
    j = (1 - i // 5) * 5 + torch.arange(5, device=device)
    side = torch.where(torch.arange(10, device=device) < 5, -1.0, 1.0)

    def loss(idx, lograte, order, first, tie):
        rate = lograte.exp()
        raw = survival(rate, 1.0)
        if mode == "solo":
            pred = raw
        else:
            prev = raw
            for _ in range(2):
                at = torch.cat([torch.ones_like(prev[..., :1]), prev[..., :-1]], -1)
                midpoint = (prev * at).clamp_min(1e-16).sqrt()
                if mode == "shuffle":
                    midpoint = midpoint.reshape(*idx.shape, 2, 5, 4).roll(1, -2).reshape(*idx.shape, 10, 4)
                weights = midpoint[:, :, j, :]
                if mode != "gradient":
                    weights = weights.detach()
                prev = survival(rate, weights)
            pred = prev
        y = truth[idx]
        residual = 1 - pred - y
        last = residual[..., -1]
        if mode == "margin":
            # Replace the independent margin term in the matched baseline.
            diff = (1 - raw[..., -1] - y[..., -1]) @ side
            return 4 * ((last @ side).square() - diff.square()).sum()
        if mode == "joint":
            return 4 * last.square().sum() + 2 * (last @ side).square().sum()
        if mode == "clock":
            return residual.square().sum()
        return 4 * last.square().sum()

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    mode = os.environ.get("OPALINE", "active")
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
