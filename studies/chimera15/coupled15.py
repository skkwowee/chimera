"""Compare joint and factorized teammate and opponent state likelihoods."""

import torch
from equal15 import extra
from scene15 import main

MODES = ("independentpair", "coupled", "within", "across")


def pairs(prior, logp, t, left, right, joint):
    selected = logp.gather(-1, t.clamp_min(0)[:, None, :, None].expand(-1, prior.size(1), -1, 1)).squeeze(-1)
    valid = (t[:, left] >= 0) & (t[:, right] >= 0)
    if joint:
        scores = (prior[:, :, None] + selected[:, :, left] + selected[:, :, right]).logsumexp(1)
    else:
        marginal = (prior[:, :, None] + selected).logsumexp(1)
        scores = marginal[:, left] + marginal[:, right]
    return -(scores * valid).sum(1) / valid.sum(1).clamp_min(1) / 2


def objective(inputs, h, r, mode):
    apply = extra(inputs, h, r, "partial")
    a, b = torch.triu_indices(10, 10, 1, device=inputs[0].device)
    if mode in ("within", "across"):
        keep = (a // 5 == b // 5) == (mode == "within")
        a, b = a[keep], b[keep]

    def score(model, batch, cost, t, states, outputs):
        _, prior, logp = outputs
        original = apply(model, batch, cost, t, states, outputs)
        return original + 0.25 * pairs(prior, logp, states[batch], a, b, mode != "independentpair")

    return score


def check():
    torch.manual_seed(27)
    p = torch.randn(4, 4).log_softmax(1)
    logits = torch.randn(4, 1, 10, 5, requires_grad=True)
    prob = logits.log_softmax(-1).expand(-1, 4, -1, -1)
    t = torch.randint(-1, 5, (4, 10))
    t[0] = -1
    a, b = torch.triu_indices(10, 10, 1)
    loss = pairs(p, prob, t, a, b, True)
    torch.testing.assert_close(loss, pairs(p, prob, t, a, b, False))
    assert loss[0] == 0
    loss.sum().backward()
    assert torch.isfinite(logits.grad).all()
    states = torch.tensor([[0, 0], [0, 1]])
    same = torch.tensor([[[[0.99, 0.01], [0.99, 0.01]], [[0.01, 0.99], [0.01, 0.99]]]]).expand(2, -1, -1, -1).log()
    prior = torch.full((2, 2), 0.5).log()
    assert pairs(prior, same, states, [0], [1], True)[0] < pairs(prior, same, states, [0], [1], True)[1]
    torch.testing.assert_close(*pairs(prior, same, states, [0], [1], False).unbind())


if __name__ == "__main__":
    check()
    main("coupled", MODES, extra=objective, save_players=True)
