"""Cross team health supervision with matched posture and orientation assignments."""

import numpy as np
import torch
from proxy15 import main
from rotations15 import FRESH, make
from swing15 import DEST

MODES = ("off", "sign", "state", *(f"pair{k}" for k in range(5)))


def transform(inputs, mode):
    _, x, live = inputs
    if mode in ("off", "sign"):
        return x
    assert mode in MODES
    kind, k = ("state", 0) if mode == "state" else ("combined", int(mode[-1]))
    return torch.cat([make(a, b, kind, k) for a, b in zip(x.split(512), live.split(512), strict=True)])


if __name__ == "__main__":
    main("proxyroles", FRESH, MODES, transform)
    np.testing.assert_allclose(
        np.load(DEST / "proxyroles-off.npy"), np.load(DEST / "rotation-off-0.npy"), rtol=0, atol=1e-6
    )
