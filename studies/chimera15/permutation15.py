"""Optimize the exact within-team assignment likelihood for at most five players."""

import torch
from equal15 import extra
from roster15 import ORDER
from scene15 import main
from torch.nn import functional as F

MODES = ("weak", "strong", "moves")


def matrices(device):
    return F.one_hot(torch.tensor(ORDER, device=device), 5).float().flatten(1).T


def assignment(logp, t, perm):
    labels = t.reshape(-1, 5)
    active = labels >= 0
    target = F.one_hot(labels.clamp_min(0), 5).float() * active[:, :, None]
    cost = logp.reshape(-1, 5, 5) @ target.transpose(1, 2)
    # Exclude permutations crossing the active/inactive boundary.
    crossed = active[:, :, None] != active[:, None, :]
    scores = cost.masked_fill(crossed, -1e4).flatten(1) @ perm
    multiplicity = (target.sum(1) + 1).lgamma().sum(1) + (1 + (~active).sum(1)).float().lgamma()
    nll = scores.logsumexp(1) - scores[:, 0] - multiplicity
    return nll.view(-1, 2).sum(1) / active.view(-1, 10).sum(1).clamp_min(1)


def objective(inputs, h, r, mode):
    apply = extra(inputs, h, r, "partial")
    perm = matrices(inputs[0].device)

    def compute(model, batch, cost, t, states, outputs):
        base = apply(model, batch, cost, t, states, outputs)
        _, prior, logp = outputs
        marginal = (prior[:, :, None, None] + logp).logsumexp(1)
        labels = states[batch]
        if mode == "moves":
            labels = labels.masked_fill(labels == 0, -1)
        return base + (0.1 if mode == "weak" else 0.4) * assignment(marginal, labels, perm)

    return compute


def check():
    perm = matrices("cpu")
    t = torch.tensor([[-1] * 10, [0, 1, 1, -1, -1] + [-1] * 5, [1] * 10, [0, 1, 2, 3, 4] * 2])
    p = torch.zeros(4, 10, 5, requires_grad=True)
    v = assignment(p.log_softmax(2), t, perm)
    torch.testing.assert_close(v, torch.tensor([0.0, 3.0, 0.0, 120.0]).clamp_min(1).log() / torch.tensor([1, 3, 10, 5]))
    v.sum().backward()
    assert torch.isfinite(p.grad).all()
    good = F.one_hot(t.clamp_min(0), 5).float() * 20
    torch.testing.assert_close(assignment(good.log_softmax(2), t, perm), torch.zeros(4), atol=1e-5, rtol=0)


if __name__ == "__main__":
    check()
    main("permutation", MODES, extra=objective, save_players=True)
