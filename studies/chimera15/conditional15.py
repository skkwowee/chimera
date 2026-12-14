"""Additional conditional and joint probability losses for the direction of a change."""

import torch
from scene15 import main
from torch.nn import functional as F

MODES = ("conditional", "joint_events", "combined", "balanced")


def penalty(q, y, mode):
    move = q[:, [0, 2]]
    event = torch.stack([y == 0, y == 2], dim=1).to(q.dtype)
    cond = move / move.sum(1, keepdim=True).clamp_min(1e-8)
    direction = -(event * cond.clamp_min(1e-8).log()).sum(1)
    joint = F.binary_cross_entropy(move.clamp(1e-7, 1 - 1e-7), event, reduction="none").sum(1)
    if mode == "conditional":
        return direction
    if mode == "joint_events":
        return joint
    if mode == "combined":
        return 0.5 * (direction + joint)
    assert mode == "balanced"
    return 3 * direction


def extra(inputs, h, r, mode):
    def compute(model, batch, original, t, states, outputs):
        return original + penalty(outputs[0], t[batch], mode)

    return compute


def check():
    torch.manual_seed(15)
    z = torch.randn(24, 3, requires_grad=True)
    y = torch.arange(24) % 3
    for mode in MODES:
        p = z.softmax(1)
        a = penalty(p, y, mode)
        torch.testing.assert_close(a, penalty(p.flip(1), 2 - y, mode))
        grad = torch.autograd.grad(a.sum(), z)[0]
        assert torch.isfinite(grad).all()
        if mode in ("conditional", "balanced"):
            assert not grad[y == 1].any()
            torch.testing.assert_close(grad[:, 1], torch.zeros_like(grad[:, 1]), atol=1e-6, rtol=0)
        else:
            assert grad[y == 1].abs().sum() > 0
    print("Conditional checks passed", flush=True)


if __name__ == "__main__":
    check()
    main("conditional", MODES, extra=extra)
