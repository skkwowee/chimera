"""Refine the direction outcome using exact reductions or a two-team indicator."""

import torch
from counts15 import outcomes
from scene15 import main


def joint(outputs, alive):
    _, prior, logp = outputs
    p = (logp[..., 0].exp() * alive[:, None, :].bool()).reshape(len(alive), -1, 2, 5)
    mass = torch.ones_like(p[..., :1])
    for x in p.split(1, dim=-1):
        z = torch.zeros_like(x)
        mass = torch.cat((mass * (1 - x), z), -1) + torch.cat((z, mass * x), -1)
    return (prior.exp()[:, :, None, None] * mass[:, :, 0, :, None] * mass[:, :, 1, None, :]).sum(1)


def extra(inputs, h, r, mode):
    def apply(model, batch, cost, t, states, outputs):
        table = joint(outputs, inputs[2][batch])
        target = t[batch]
        counts = (states[batch] == 0).reshape(-1, 2, 5).sum(-1)
        known = states[batch].ge(0).any(-1)
        base = outputs[0].gather(1, target[:, None]).flatten()
        if mode == "both":
            a = torch.arange(6, device=batch.device)
            sign = (a[None, :] - a[:, None]).sign() + 1
            both = (a[None, :] > 0) & (a[:, None] > 0)
            match = (sign == target[:, None, None]) & (both == (counts > 0).all(1)[:, None, None])
            fine = (table * match).sum((1, 2))
        else:
            fine = table.flatten(1).gather(1, (6 * counts[:, 0] + counts[:, 1])[:, None]).flatten()
        strength = 0.5 if mode == "halfcount" else 1.0
        return cost + strength * known * (base.clamp_min(1e-8).log() - fine.clamp_min(1e-8).log())

    return apply


def check():
    torch.manual_seed(1515)
    alive = torch.rand(64, 10) > 0.25
    prior = torch.randn(64, 4).log_softmax(1)
    logits = torch.randn(64, 4, 10, 5, requires_grad=True)
    logp = logits.log_softmax(-1)
    p = logp[..., 0].exp() * alive[:, None, :]
    q = (prior.exp()[:, :, None] * outcomes(p)).sum(1)
    table = joint((q, prior, logp), alive)
    recovered = torch.stack(
        [table.tril(-1).sum((1, 2)), table.diagonal(dim1=1, dim2=2).sum(1), table.triu(1).sum((1, 2))], 1
    )
    torch.testing.assert_close(recovered, q)
    table.square().sum().backward()
    assert torch.isfinite(logits.grad).all()


if __name__ == "__main__":
    check()
    main("jointcount", ("both", "halfcount", "exactcount"), extra=extra)
