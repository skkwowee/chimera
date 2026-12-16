"""Supervise future separation of one teammate on each side alongside winner prediction."""

import sys

import numpy as np
import torch
from pairflow15 import Messages
from partnernav15 import augment
from partnerpath15 import geometry
from steady15 import main
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts
from torch import nn
from widest15 import targets as targets

MODES = ("moving", "current", "shifted", "none")


class Wide(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.separate = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))
        self.keep = nn.Sequential(nn.Linear(119, 32), nn.SiLU(), nn.Linear(32, 2))

    def readout(self, c, z, valid):
        who = self.separate(z).transpose(1, 2).reshape(len(c), 2, 2, 5).log_softmax(-1)
        keep = self.keep(torch.cat([z.mean(1), c], 1))[:, :, None, None]
        self.logp = torch.cat(
            [who + nn.functional.logsigmoid(keep), nn.functional.logsigmoid(-keep).expand(-1, -1, 2, 1)], 3
        )
        return super().readout(c, z, valid)


def cost(model, b, t, w, mode):
    truth = t[b, int(mode == "current")].clone()
    if mode == "shifted":
        truth[..., :5] = truth[..., :5].roll(1, -1)
    ce = -(model.logp[: len(b)] * truth).sum(-1).mean((1, 2))
    return (0 if mode == "none" else 0.5) * (w * ce).mean()


def train(transfer, test, modes=MODES, factory=Wide, study="widejoint", audit=None):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    device = "cpu" if test else "cuda"
    t = torch.tensor(targets(d, h, r), device=device, dtype=torch.float32)
    if test:
        c = torch.randn(7, 55)
        x = torch.randn(7, 17, 10, 76)
        a = torch.ones(7, 10, dtype=torch.bool)
        path = torch.rand(7, 3, 10, 10)
        order = [2, 4, 3, 0, 1, 7, 9, 8, 5, 6]
        for mode in modes:
            model = factory(mode).eval()
            s = model(*augment((c, x, a), mode, path))
            p = model.logp.exp()
            torch.testing.assert_close(p.sum(3), torch.ones(7, 2, 2))
            (s.sum() + cost(model, torch.arange(7), t, torch.ones(7), mode)).backward()
            assert all(torch.isfinite(v.grad).all() for v in model.parameters())
            sp = model(*augment((c, x[:, :, order], a), mode, path[:, :, order][:, :, :, order]))
            torch.testing.assert_close(sp, s)
            torch.testing.assert_close(model.logp.exp(), p[:, :, :, [2, 4, 3, 0, 1, 5]])
        print("Checked labels, probability sums, gradients and permutation")
    paths = None if test else torch.tensor(geometry(d, h, r), device=device) / 1000
    out = {}

    def view(original, mode):
        return augment(original, mode, paths)

    def auxiliary(model, b, w, mode):
        return cost(model, b, t, w, mode)

    @torch.no_grad()
    def save(model, c, x, alive, te, j):
        if audit is not None:
            audit(model, c, x, alive, te, j)
        if model.mode == "none":
            return
        if model.mode not in out:
            out[model.mode] = np.zeros((len(dev), 2, 2, 6), np.float32)
        for b in te.split(512):
            model(c[b], x[b], alive[b])
            out[model.mode][b.cpu().numpy()] += model.logp.exp().cpu().numpy() / len(FRESH)

    main(
        transfer,
        test,
        view,
        modes,
        study=study,
        seeds=FRESH,
        after_fit=save,
        factory=factory,
        auxiliary=auxiliary,
        uniform_modes=modes,
    )
    prefix = study + ("maps" if transfer else "")
    for mode, v in out.items():
        np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
        np.save(DEST / f"{prefix}-local-{mode}.npy", v)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("widejoint", MODES))
    else:
        train(transfer, "--test" in sys.argv)
