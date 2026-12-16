"""Learn how a team's observed health loss is distributed among five teammates."""

import numpy as np
import torch
from difference15 import Difference
from proxy15 import main
from rotations15 import FRESH
from swing15 import DEST

MODES = ("sign", "uniform", *(f"share{i}" for i in range(5)))


class Share(Difference):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.share = torch.nn.Linear(64, 1, bias=False)

    def readout(self, c, z, valid):
        self.hidden = z
        return super().readout(c, z, valid)

    def penalty(self, target, mode):
        if mode == "sign":
            return 0.0
        a = self.share(self.hidden).reshape(-1, 2, 5)
        valid = target.sum(-1) > 0
        q = torch.full_like(target, 0.2) if mode == "uniform" else target.roll(int(mode[-1]), -1)
        return -0.1 * ((q * a.log_softmax(-1)).sum(-1) * valid).sum() / valid.sum().clamp_min(1)


def shares(h, idx, full, eligible):
    rows = np.flatnonzero(full & eligible)
    assert (idx[rows] >= 0).all()
    lost = (h[rows, -1, :, 5] - h[idx[rows], -1, :, 5]).reshape(-1, 2, 5)
    assert (lost >= 0).all()
    out = np.zeros((len(h), 2, 5), np.float32)
    out[rows] = lost / lost.sum(-1, keepdims=True).clip(min=1)
    np.testing.assert_allclose(out[rows].sum(-1), (lost.sum(-1) > 0).astype(float), atol=1e-6)
    print("Full windows and teams with observed loss", len(rows), (lost.sum(-1) > 0).sum())
    return out


if __name__ == "__main__":
    main("shareloss", FRESH, MODES, player_task=(Share, shares))
    np.testing.assert_allclose(
        np.load(DEST / "shareloss-sign.npy"), np.load(DEST / "proxyroles-sign.npy"), rtol=0, atol=1e-6
    )
