"""Score a surviving player's movement conditional on the team outcome in training."""

import torch
from counts15 import outcomes
from equal15 import extra
from scene15 import main

MODES = ("marginal", "detached", "joint")


def movement(outputs, active, y, states, mode):
    _, prior, logp = outputs
    live = logp[..., 1:].logsumexp(-1)
    weights = prior[:, :, None] + live
    if mode != "marginal":
        # For each player i, force survival and integrate over the other nine.
        mask = ~torch.eye(10, dtype=torch.bool, device=y.device)
        prob = logp[..., 0].exp() * active[:, None, :].bool()
        conditional = outcomes(prob[:, :, None, :] * mask)
        event = conditional.gather(-1, y[:, None, None, None].expand(-1, prior.shape[1], 10, 1)).squeeze(-1)
        weights = weights + event.clamp_min(1e-12).log()
    if mode == "detached":
        weights = weights.detach()
    conditional_move = logp[..., 1:] - live[..., None]
    marginal = (weights.log_softmax(1)[..., None] + conditional_move).logsumexp(1)
    selected = marginal.gather(-1, (states - 1).clamp_min(0)[..., None]).squeeze(-1)
    known = states > 0
    return -(selected * known).sum(1) / known.sum(1).clamp_min(1)


def objective(inputs, h, r, mode):
    base = extra(inputs, h, r, "partial")

    def apply(model, batch, cost, t, states, outputs):
        return base(model, batch, cost, t, states, outputs) + 0.25 * movement(
            outputs, inputs[2][batch], t[batch], states[batch], mode
        )

    return apply


def check():
    torch.manual_seed(31)
    logits = torch.randn(6, 4, 10, 5, requires_grad=True)
    p = logits.log_softmax(-1)
    prior = torch.randn(6, 4).log_softmax(1)
    active = torch.rand(6, 10) > 0.3
    t = torch.arange(6) % 3
    s = torch.randint(0, 5, (6, 10)).masked_fill(~active, -1)
    s[0] = -1
    for mode in MODES:
        a = movement((None, prior, p), active, t, s, mode)
        b = movement((None, prior, p.roll(5, 2)), active.roll(5, 1), 2 - t, s.roll(5, 1), mode)
        torch.testing.assert_close(a, b)
        assert a[0] == 0
        assert torch.isfinite(torch.autograd.grad(a.sum(), logits, retain_graph=True)[0]).all()
    single = (None, prior[:, :1], p[:, :1])
    torch.testing.assert_close(movement(single, active, t, s, "marginal"), movement(single, active, t, s, "joint"))


if __name__ == "__main__":
    check()
    main("evidence", MODES, extra=objective, save_players=True)
