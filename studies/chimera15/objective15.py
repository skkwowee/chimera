"""Compare proper scoring rules and a within-batch pairwise ranking term."""

from functools import partial

import torch
from sequence15 import run
from torch.nn import functional as F


def objective(z, y, weight, mode):
    p = z.sigmoid()
    ce = F.binary_cross_entropy_with_logits(z, y, weight=weight)
    brier = 2 * ((p - y).square() * weight).mean()
    if mode == "brier":
        return brier
    if mode == "mixed":
        return (ce + brier) / 2
    if mode == "spherical":
        norm = (p.square() + (1 - p).square()).sqrt()
        return ((1 - (p * y + (1 - p) * (1 - y)) / norm) * weight).mean() * 1.41421356
    if mode == "boost":
        return (torch.exp((0.5 - y) * z) * weight).mean()
    if mode in ["rank25", "rank75"]:
        pair = (y[:, None] > y[None, :]) * weight[:, None] * weight[None, :]
        ranking = (pair * F.softplus(z[None, :] - z[:, None])).sum() / pair.sum().clamp_min(1e-8)
        return ce + ranking * (0.25 if mode == "rank25" else 0.75)
    raise ValueError(mode)


MODES = ["mixed", "brier", "spherical", "boost", "rank25", "rank75"]


def check():
    for mode in MODES:
        # Expected binary loss at the true probability has zero logit derivative.
        for prob in [0.1, 0.35, 0.7]:
            z = torch.logit(torch.tensor(prob, dtype=torch.double)).requires_grad_()
            y = z.new_tensor([0.0, 1.0])
            w = z.new_tensor([1 - prob, prob])
            objective(z.expand(2), y, w, mode).backward()
            assert abs(z.grad.item()) < 1e-8
        for y in [torch.zeros(5), torch.ones(5), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])]:
            z = torch.zeros_like(y, requires_grad=True)
            objective(z, y, torch.ones_like(y), mode).backward()
            assert torch.isfinite(z.grad).all() and (z.grad * (1 - 2 * y) > 0).all()
    print("Gradient checks passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="loss",
        table="loss",
        objectives={m: partial(objective, mode=m) for m in MODES},
    )
