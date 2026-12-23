"""One-seed matched controls at constant differential weight."""

import numpy as np
from crocoiteeuclasebalancenet16 import GRID, ROOT, STATE, development, g, sample, torch, train, transform

FILE = ROOT / "crocoiteeuclasebalancecue-local.npz"
MODES = ("full", "wrong", "mute", "stale", "freeze", "solo", "nostep", "nohurt", "noshot", "direct")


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
        x = np.zeros((len(q), 10, 5, 86), "f")
        mask = np.zeros(x.shape[:3], bool)
        y = np.zeros((len(q), 10, 10), "f")
        mask[t, u] = a["live"]
        y[t, u] = a["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        for mode in MODES:
            x[t, u] = transform(a, mode)
            lab = y.copy()
            if mode == "direct":
                lab[:, :, 3:] = 0
            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                out[split + "_" + mode] = train(x, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), 7731)[t, u]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
