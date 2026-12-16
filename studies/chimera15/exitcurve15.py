"""Fit each active player's ten-, twenty- and thirty-second exit probabilities."""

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

MODES = ("moving", "side", "direct", "none")


def labels(h):
    t = np.load(DEST / "firsttick_local.npy")[:, :10]
    active = h[:, -1, :, 5] > 0
    np.testing.assert_array_equal(active, t != 0)
    bins = np.searchsorted([640, 1280, 1920], np.where(t > 0, t, 1921))
    exact = np.eye(4, dtype=np.float32)[bins] * active[:, :, None]
    side = exact.reshape(-1, 2, 5, 4).sum(2, keepdims=True)
    avg = side / side.sum(3, keepdims=True).clip(min=1)
    uniform = (avg * active.reshape(-1, 2, 5, 1)).reshape(exact.shape)
    np.testing.assert_allclose(uniform.reshape(-1, 2, 5, 4).sum(2, keepdims=True), side, atol=1e-6)
    return exact, uniform


class Curve(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.bin_head = nn.Sequential(nn.Linear(119, 48), nn.SiLU(), nn.Linear(48, 4))

    def readout(self, c, z, valid):
        self.raw = self.bin_head(torch.cat([z, c[:, None].expand(-1, 10, -1)], -1))
        return super().readout(c, z, valid)


def cost(logits, t, w, mode):
    per = -(t * logits.log_softmax(-1)).sum((1, 2)) / t.sum((1, 2)).clamp_min(1)
    return (0 if mode == "none" else 0.5) * (per * w).mean()


def train(transfer, test, modes=MODES, study="exitcurve", objective=cost):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    device = "cpu" if test else "cuda"
    exact, uniform = [torch.tensor(z, device=device) for z in labels(h)]
    if test:
        c = torch.randn(7, 55)
        x = torch.randn(7, 17, 10, 76)
        alive = exact[:7].sum(2) > 0
        path = torch.rand(7, 3, 10, 10)
        order = [2, 4, 3, 0, 1, 9, 5, 6, 7, 8]
        for mode in modes:
            model = Curve(mode).eval()
            s = model(*augment((c, x, alive), mode, path))
            raw = model.raw
            sp = model(*augment((c, x[:, :, order], alive[:, order]), mode, path[:, :, order][:, :, :, order]))
            torch.testing.assert_close(sp, s)
            torch.testing.assert_close(model.raw, raw[:, order])
            (objective(raw, exact[:7], torch.ones(7), mode) + s.sum()).backward()
            assert all(torch.isfinite(v.grad).all() for v in model.parameters())
        print("Checked time targets, permutation and gradients")
    paths = None if test else torch.tensor(geometry(d, h, r), device=device) / 1000
    out = {}

    def view(original, mode):
        return augment(original, mode, paths)

    def auxiliary(model, b, w, mode):
        return objective(model.raw[: len(b)], (uniform if mode == "side" else exact)[b], w, mode)

    @torch.no_grad()
    def save(model, c, x, alive, te, j):
        if model.mode == "none":
            return
        if model.mode not in out:
            out[model.mode] = np.zeros((len(dev), 10, 3), np.float32)
        for b in te.split(512):
            model(c[b], x[b], alive[b])
            p = model.raw.softmax(-1).cumsum(-1)[:, :, :3] * alive[b, :, None]
            out[model.mode][b.cpu().numpy()] += p.cpu().numpy() / len(FRESH)

    main(
        transfer,
        test,
        view,
        modes,
        study=study,
        seeds=FRESH,
        after_fit=save,
        factory=Curve,
        auxiliary=auxiliary,
        uniform_modes=modes,
    )
    prefix = study + ("maps" if transfer else "")
    for mode, v in out.items():
        assert (np.diff(v, axis=2) >= 0).all() and v.max() <= 1.000001
        np.testing.assert_array_equal(v[:, :, 0] > 0, h[: len(dev), -1, :, 5] > 0)
        np.save(DEST / f"{prefix}-local-{mode}.npy", v)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("exitcurve", MODES))
    else:
        train(transfer, "--test" in sys.argv)
