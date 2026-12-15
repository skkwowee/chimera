"""Check direct direction after retraining with matched team action inputs."""

import numpy as np
from checkactorside15 import main
from slotinput15 import MODES, check
from swing15 import DEST


def verify():
    check()
    for mode in ("state", "pooled"):
        raw = np.load(DEST / f"slotinput-{mode}.npy")
        audit = np.load(DEST / f"slotinput-audit-{mode}.npy")
        np.testing.assert_allclose(raw, audit[..., 1], rtol=0, atol=1e-7)
        if mode == "state":
            np.testing.assert_allclose(raw, audit[..., 0], rtol=0, atol=1e-7)


if __name__ == "__main__":
    verify()
    main("slotinput", MODES)
