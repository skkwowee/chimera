"""Which recent demo cues help forecast a return death?"""

import numpy as np
from crocoiteeuclasecuesource16 import GRID, KIT, design, history, variants
from crocoiteeuclaseduelisttrade16 import (
    ROOT,
    SEEDS,
    conditional,
    data,
    development,
    g,
    objective,
    sample,
    torch,
    train,
)

FILE = ROOT / "crocoiteeuclaseechocue-local.npz"
MODES = ("rich", "rotate", "old", "foot")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    out = {}
    with np.load(GRID) as b, np.load(KIT) as kit:
        make = variants(z, b, history(z, b), design(b, kit, "combined"))
        np.testing.assert_array_equal(make("clean"), x[t, u])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            x[t, u] = make(mode)
            fn = conditional(y, objective(hp, truth, "one"))
            forecasts = []
            for seed in SEEDS:
                v = train(x, y, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed, heads=5, edge_loss=fn, outputs=7)[
                    t, u
                ]
                a, b = v[:, 5].copy(), v[:, 6].copy()
                p = b * (1 - a) / (b * (1 - a) + a * (1 - b)).clip(1e-20)
                v[:, 6] = p * v[:, 2]
                v[:, 5] = v[:, 2] - v[:, 6]
                forecasts.append(v)
            out[split + "_" + mode] = np.mean(forecasts, axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
