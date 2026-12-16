"""Jointly learn the ten-second branch and final winner, then marginalize the branch."""

import sys

import numpy as np
import torch
from firstcomplete15 import tick_labels
from pairflow15 import Messages
from partnernav15 import augment
from partnerpath15 import geometry
from steady15 import main
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts
from torch import nn

MODES = ("moving", "three", "shuffled", "latent")


def targets(h, d):
    t, end = tick_labels(h)
    first = np.column_stack([t[:, :5].sum(1), t[:, 5:10].sum(1), t[:, 10]])
    ended = (end <= 640)[:, None]
    full = np.column_stack([first * ~ended, first * ended])
    np.testing.assert_allclose(full.sum(1), 1, atol=1e-6)
    assert len(d) == len(full)
    return full


class Joint(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.out[-1] = nn.Linear(96, 12)

    def readout(self, c, z, valid):
        self.raw = super().readout(c, z, valid).reshape(len(c), 2, 6)
        marginal = self.raw.logsumexp(2)
        return marginal[:, 1] - marginal[:, 0]


def cost(model, b, w, mode, t, y):
    target = t[b]
    if mode == "shuffled":
        target = target.roll(1, 0)
    # Winner likelihood is in the main objective. Add the conditional branch likelihood.
    logits = model.raw[torch.arange(len(b), device=b.device), y[b]]
    if mode == "three":
        logits = logits.reshape(-1, 2, 3).logsumexp(1)
        target = target.reshape(-1, 2, 3).sum(1)
    ce = -(target * logits.log_softmax(1)).sum(1)
    return (0 if mode == "latent" else 0.5) * (w * ce).mean()


def train(transfer, test):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    device = "cpu" if test else "cuda"
    t = torch.tensor(targets(h, d), device=device, dtype=torch.float32)
    y = torch.tensor(d.win.to_numpy(copy=True), device=device, dtype=torch.long)
    if test:
        c = torch.randn(7, 55)
        x = torch.randn(7, 17, 10, 76)
        a = torch.ones(7, 10, dtype=torch.bool)
        paths = torch.rand(7, 3, 10, 10)
        order = [2, 4, 3, 0, 1, 9, 5, 6, 7, 8]
        for mode in MODES:
            model = Joint(mode).eval()
            s = model(*augment((c, x, a), mode, paths))
            p = model.raw.flatten(1).softmax(1).reshape(-1, 2, 6)
            torch.testing.assert_close(s.sigmoid(), p[:, 1].sum(1))
            torch.testing.assert_close(
                s, model(*augment((c, x[:, :, order], a), mode, paths[:, :, order][:, :, :, order]))
            )
            (s.sum() + cost(model, torch.arange(7), torch.ones(7), mode, t, y)).backward()
            assert all(torch.isfinite(v.grad).all() for v in model.parameters())
        print("Checked branches, winner marginals, gradients and permutation")
    paths = None if test else torch.tensor(geometry(d, h, r), device=device) / 1000
    out = {}

    def view(original, mode):
        return augment(original, mode, paths)

    def objective(model, b, w, mode):
        return cost(model, b, w, mode, t, y)

    @torch.no_grad()
    def save(model, c, x, alive, te, j):
        if model.mode not in out:
            out[model.mode] = np.zeros((len(dev), 2, 6), np.float32)
        for b in te.split(512):
            model(c[b], x[b], alive[b])
            out[model.mode][b.cpu().numpy()] += model.raw.flatten(1).softmax(1).reshape(-1, 2, 6).cpu().numpy() / len(
                FRESH
            )

    main(
        transfer,
        test,
        view,
        MODES,
        study="branchjoint",
        seeds=FRESH,
        after_fit=save,
        factory=Joint,
        auxiliary=objective,
    )
    prefix = "branchjointmaps" if transfer else "branchjoint"
    for key, v in out.items():
        np.testing.assert_allclose(v.sum((1, 2)), 1, atol=1e-6)
        np.testing.assert_allclose(v[:, 1].sum(1), np.load(DEST / f"{prefix}-{key}.npy").mean(0), atol=1e-6)
        np.save(DEST / f"{prefix}-local-{key}.npy", v)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("branchjoint", MODES))
    else:
        train(transfer, "--test" in sys.argv)
