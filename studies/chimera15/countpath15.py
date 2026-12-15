"""Learn both two- and five-second count changes as a joint nine-outcome path."""

from itertools import product

import torch
from counts15 import outcomes
from equal15 import extra
from scene15 import main
from timing15 import Timing, penalties
from torch.nn.functional import pad
from transitions15 import targets

MODES = ("quarter", "fullpath", "plus")


def joint(lost, fraction):
    # Axes are changes to the two-second and five-second count differences.
    mass = torch.ones_like(lost[..., :1, None])
    for i in range(10):
        p = lost[..., i, None, None]
        e = p * fraction[..., i, None, None]
        keep = (1, 0) if i < 5 else (0, 1)
        move = keep[::-1]
        mass = pad(mass * (1 - p), keep + keep) + pad(mass * (p - e), move + keep) + pad(mass * e, move + move)

    def group(x):
        return torch.stack([x[..., :5].sum(-1), x[..., 5], x[..., 6:].sum(-1)], -1)

    return group(group(mass).transpose(-2, -1)).transpose(-2, -1)


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, _ = targets(d, h, r)
    first = states[:, :, 0] == 0
    assert not (first & (states[:, :, 1] != 0)).any()
    early = torch.tensor(first, device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            final, prior, logp = outputs
            live = inputs[2][batch]
            lost = logp[..., 0].exp() * live[:, None, :].bool()
            path = (joint(lost, model.early) * prior.exp()[:, :, None, None]).sum(1)
            count = early[batch].long().reshape(-1, 2, 5).sum(-1)
            start = 1 + (count[:, 1] - count[:, 0]).sign()
            end = t[batch]
            index = torch.arange(len(batch), device=batch.device)
            conditional = path[index, start, end].clamp_min(1e-10).log() - final[index, end].clamp_min(1e-10).log()
            known = labels[batch].ge(0).any(1)
            value = value - (1.0 if mode == "fullpath" else 0.25) * conditional * known
            if mode == "plus":
                individual, _ = penalties(outputs, live, model.early, labels[batch], early[batch])
                value = value + 0.5 * individual
            return value

        return apply

    return objective


def check():
    torch.manual_seed(26)
    p = torch.rand(4, 4, 10, dtype=torch.double, requires_grad=True)
    f = torch.rand_like(p, requires_grad=True)
    q = joint(p, f)
    torch.testing.assert_close(q.sum(-2), outcomes(p))
    torch.testing.assert_close(q.sum(-1), outcomes(p * f))
    torch.testing.assert_close(q.flip((-2, -1)), joint(p.roll(5, -1), f.roll(5, -1)))
    q.square().sum().backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(f.grad).all()
    with torch.no_grad():
        tiny = torch.zeros(10, dtype=torch.double)
        tiny[[0, 1, 5]] = p[0, 0, [0, 1, 5]]
        timing = f[0, 0]
        probs = torch.stack([1 - tiny, tiny * (1 - timing), tiny * timing], -1)
        expected = torch.zeros(3, 3, dtype=torch.double)
        for i, j, k in product(range(3), repeat=3):

            def sign(cut, i=i, j=j, k=k):
                diff = int(k >= cut) - int(i >= cut) - int(j >= cut)
                return 1 + (diff > 0) - (diff < 0)

            expected[sign(2), sign(1)] += probs[0, i] * probs[1, j] * probs[5, k]
        torch.testing.assert_close(joint(tiny, timing), expected)


if __name__ == "__main__":
    check()
    main("countpath", MODES, extra=setup(), factory=Timing, save_players=True)
