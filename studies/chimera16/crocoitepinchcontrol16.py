"""Hold position fixed while varying orientation, cues and coverage."""

import numpy as np
from crocoitepinchnet16 import ROOT, build, context, development, fit, g, sample, targets, torch

FILE = ROOT / "crocoitepinchcontrol-fields-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = targets(z)
    make = build(z, a)
    board = context(z, a)
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("past", "wrong", "static", "swap", "fake", "unsigned"):
            if split != "strict" and mode in ("fake", "unsigned", "swap"):
                continue
            a[split + "_" + mode] = fit(make(mode), board, a, tr[:, s], te[:, s], 729)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
