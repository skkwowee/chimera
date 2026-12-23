"""Repeat matched health supervision contrasts across initialization and minibatch seeds."""

import numpy as np
from crocoiteeuclasechainjoint16 import GRID, ROOT, STATE, development, g, sample, torch, train, transform

FILE = ROOT / "crocoiteeuclasechainseed-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as a, np.load(STATE) as b:
        t, u = a["t"], a["u"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        i = a["s"][q]
        np.testing.assert_array_equal(a["s"], b["s"])
        hp = (b["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        win = b["y"][q].astype("f")
        x = np.zeros((len(q), 10, 5, 86), "f")
        mask = np.zeros(x.shape[:3], bool)
        y = np.zeros((len(q), 10, 10), "f")
        x[t, u] = transform(a, "full")
        mask[t, u] = a["live"]
        y[t, u] = a["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        np.testing.assert_array_equal(mask.any(2), hp != 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for seed in (177, 3207):
            for mode in ("base", "strong", "both"):
                out[split + "_" + mode + str(seed)] = train(x, y, mask, hp, win, tr[:, i], te[:, i], mode, seed)[t, u]
                print(split, mode, seed, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
