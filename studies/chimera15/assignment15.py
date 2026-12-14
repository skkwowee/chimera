"""Rank the observed player-state assignment against within-team swaps."""

import torch
from scene15 import main
from torch.nn import functional as F

MODES = ("control", "movement", "status", "all")


def ranking(logp, t, mode, left, right):
    if mode == "status":
        logp = torch.stack((logp[..., 0], logp[..., 1:].logsumexp(-1)), -1)
        t = t.clamp_max(1)
    labels = t.clamp_min(0)

    def at(i, j):
        return logp[:, i].gather(-1, labels[:, j, None]).squeeze(-1)

    correct = at(left, left) + at(right, right)
    swapped = at(left, right) + at(right, left)
    cutoff = 1 if mode == "movement" else 0
    use = (t[:, left] >= cutoff) & (t[:, right] >= cutoff) & (t[:, left] != t[:, right])
    return (F.softplus(swapped - correct) * use).sum(1) / use.sum(1).clamp_min(1)


def extra(inputs, h, r, mode):
    a, b = torch.triu_indices(10, 10, 1, device=inputs[0].device)
    keep = a // 5 == b // 5
    left, right = a[keep], b[keep]

    def compute(model, batch, original, t, states, outputs):
        if mode == "control":
            return original
        _, prior, logp = outputs
        player = (prior[:, :, None, None] + logp).logsumexp(1)
        return original + 0.25 * ranking(player, states[batch], mode, left, right)

    return compute


def check():
    t = torch.tensor([[0, 1], [1, 2], [-1, -1]])
    p = torch.full((3, 2, 5), 0.05)
    p.scatter_(2, t.clamp_min(0).unsqueeze(-1), 0.8)
    logp = p.log().requires_grad_()
    for mode in MODES[1:]:
        good = ranking(logp, t, mode, [0], [1])
        bad = ranking(logp, t.flip(1), mode, [0], [1])
        assert good[2] == bad[2] == 0
        assert (good <= bad).all() and good.sum() < bad.sum()
        good.sum().backward()
    assert torch.isfinite(logp.grad).all()
    print("Assignment checks passed", flush=True)


if __name__ == "__main__":
    check()
    main("assignment", MODES, extra=extra, save_players=True)
