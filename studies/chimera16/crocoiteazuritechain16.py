"""Learn sight-to-damage paths. The direct damage and component heads
share the same prefix, optimization, regularization and round folds."""

import numpy as np
from crocoiteazuriteduel16 import FILE as DUEL
from crocoiteazuriteduel16 import ROOT, data, development, fit, g, sample, torch

FILE = ROOT / "crocoiteazuritechain-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = data(z)
    s = out["s"][out["q"]]
    y = out["y"]
    hit = y[:, 5] > 0
    seen = y[:, 0] > 0
    alone = y[:, 2] > 0
    guard = y[:, 3] > 0
    kind = np.select([alone, guard, seen], [3, 2, 1], default=0)
    label = np.c_[
        hit,
        seen,
        hit & seen,
        hit & ~seen,
        ~hit & seen,
        ~hit & ~seen,
        np.eye(4)[kind] * hit[:, None],
        np.eye(4)[kind] * (~hit[:, None]),
        y[:, 6:8],
    ].astype("f")
    print(label.sum(0), flush=True)
    with np.load(DUEL) as b:
        for k in ("s", "q", "u", "v", "y"):
            np.testing.assert_array_equal(out[k], b[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "base", "mute"):
                x = make(mode)
                out[split + "_" + mode] = fit(x, label, tr[:, s], te[:, s], 601, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
