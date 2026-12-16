"""Competing player identities for the first observed roster change in ten seconds."""

import sys

import numpy as np
import torch
from pairflow15 import Messages
from partnernav15 import augment
from partnerpath15 import geometry
from revision15 import windows
from steady15 import main
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts
from torch import nn

MODES = ("moving", "direct", "side", "plain")


def labels(h, prev):
    end = np.flatnonzero((prev >= 0) & (prev[prev] >= 0))
    middle = prev[end]
    start = prev[middle]
    assert len(np.unique(start)) == len(start)
    alive = h[:, -1, :, 5] > 0
    future = np.concatenate([h[middle, 7:, :, 5], h[end, 7:, :, 5]], axis=1) > 0
    assert not (future[:, 1:] & ~future[:, :-1]).any()
    assert not (future[:, 0] & ~alive[start]).any()
    lost = alive[start, None, :] & ~future
    first = lost[np.arange(len(start)), lost.any(2).argmax(1)]
    truth = np.zeros((len(h), 11), np.float32)
    truth[start, :10] = first / first.sum(1, keepdims=True).clip(min=1)
    truth[start, 10] = ~first.any(1)
    side = truth.copy()
    mass = truth[:, :10].reshape(-1, 2, 5).sum(2, keepdims=True)
    mask = alive.reshape(-1, 2, 5)
    side[:, :10] = (mass * mask / mask.sum(2, keepdims=True).clip(min=1)).reshape(-1, 10)
    np.testing.assert_allclose(side.sum(1), truth.sum(1), atol=1e-6)
    return truth, side


class First(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.player = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.stable = nn.Linear(55, 1)

    def readout(self, c, z, valid):
        score = self.player(z).squeeze(-1).masked_fill(~valid, -1e5)
        self.logits = torch.cat([score, self.stable(c)], 1)
        return super().readout(c, z, valid)


def train(transfer, test, factory=First, study="firstout", extra_targets=None):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, _ = windows(d, h)
    t, u = labels(h, prev)
    recipes = extra_targets(h, prev, t) if extra_targets else {}
    device = "cpu" if test else "cuda"
    if test:
        order = [2, 3, 0, 4, 1, 9, 6, 5, 8, 7]
        for old, new in zip((t, u), labels(h[:, :, order], prev), strict=True):
            np.testing.assert_allclose(old[:, order + [10]], new)
        x = torch.randn(8, 17, 10, 76)
        a = torch.rand(8, 10) > 0.3
        c = torch.randn(8, 55)
        g = torch.rand(8, 3, 10, 10)
        net = factory("moving").eval()
        y = net(*augment((c, x, a), "moving", g))
        scores = net.logits
        torch.testing.assert_close(
            net(*augment((c, x[:, :, order], a[:, order]), "moving", g[:, :, order][:, :, :, order])), y
        )
        torch.testing.assert_close(net.logits, scores[:, order + [10]])
        (scores.softmax(1).square().sum() + y.sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        print("Checked permutation, gradients and labels", t.sum(), u.sum())
    path = None if test else torch.tensor(geometry(d, h, r), device=device) / 1000
    target, control = [torch.tensor(z, device=device) for z in (t, u)]

    targets = {key: torch.tensor(val, device=device) for key, val in recipes.items()}

    def view(original, mode):
        return augment(original, mode, path)

    def objective(model, b, w, mode):
        label = targets.get(mode, control if mode == "side" else target)[b]
        ce = -(model.logits[: len(b)].log_softmax(1) * label).sum(1)
        return (0 if mode == "plain" else 0.25) * (ce * w).mean()

    out = {}

    @torch.no_grad()
    def save(model, c, x, alive, te, j):
        if model.mode == "plain":
            return
        v = out.setdefault(model.mode, np.zeros((len(dev), 11), np.float32))
        for b in te.split(512):
            model(c[b], x[b], alive[b])
            v[b.cpu().numpy()] += model.logits.softmax(1).cpu().numpy() / len(FRESH)

    main(
        transfer,
        test,
        view,
        tuple(recipes) if recipes else MODES,
        study=study,
        seeds=FRESH,
        after_fit=save,
        factory=factory,
        auxiliary=objective,
    )
    prefix = study + ("maps" if transfer else "")
    for name, v in out.items():
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
        assert (v[:, :10][h[: len(dev), -1, :, 5] <= 0] == 0).all()
        np.save(DEST / f"{prefix}-local-{name}.npy", v)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("firstout", MODES))
    else:
        train(transfer, "--test" in sys.argv)
