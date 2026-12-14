"""Compare duplicate training with dropout agreement in count and player space."""

import torch
from repeatscene15 import SEEDS
from scene15 import loss, main

MODES = ("duplicate", "count", "player", "both")


def symmetric(p, q):
    return ((p - q) * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(-1) * 0.5


def players(out):
    _, prior, logp = out
    return (prior[:, :, None, None] + logp).logsumexp(1).exp()


def extra(inputs, h, r, mode):
    def compute(model, batch, original, t, states, first):
        second = model(*(a[batch] for a in inputs))
        result = (original + loss(second, t[batch], states[batch], "marginal")) / 2
        if mode in ("count", "both"):
            result = result + symmetric(first[0], second[0])
        if mode in ("player", "both"):
            live = inputs[2][batch]
            result = result + (symmetric(players(first), players(second)) * live).sum(1) / live.sum(1).clamp_min(1)
        return result

    return compute


def check():
    from scene15 import Scene

    torch.manual_seed(15)
    c = torch.randn(8, 55)
    x = torch.randn(8, 17, 10, 76)
    v = torch.ones(8, 10, dtype=torch.bool)
    v[0, 2:] = False
    m = Scene("marginal")
    a = m(c, x, v)
    b = m(c, x, v)
    for p, q in ((a[0], b[0]), (players(a), players(b))):
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        torch.testing.assert_close(symmetric(p, q), symmetric(q, p))
        assert (symmetric(p, q) >= 0).all() and not symmetric(p, p).any()
        assert symmetric(p, q).sum() > 0
    penalty = symmetric(a[0], b[0]).mean() + symmetric(players(a), players(b)).mean()
    penalty.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    print("Consistency checks passed", flush=True)


if __name__ == "__main__":
    check()
    main("consistency", MODES, SEEDS, extra=extra)
