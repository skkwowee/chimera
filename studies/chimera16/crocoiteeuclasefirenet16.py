"""Separate current actor and opponent shot histories at fixed per-fold weight."""

import numpy as np
from crocoiteeuclasebalancenet16 import GRID, ROOT, STATE, development, g, sample, torch, train, transform

FILE = ROOT / "crocoiteeuclasefirenet-local.npz"
MODES = ("full", "noshot", "actor", "rival", "delayed", "rotate")
SEEDS = (7731, 177, 3207)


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
            features = transform(a, mode)
            if mode == "actor":
                features[:, :, 49:52] = 0
            if mode == "rival":
                features[:, :, 8:11] = 0
            if mode == "delayed":
                for off in (8, 49):
                    features[:, :, off : off + 2] = transform(a, "stale")[:, :, off : off + 2]
            if mode == "rotate":
                features[:, :, 49:51] = np.take_along_axis(features[:, :, 49:51], a["order"][:, :, None], axis=1)
            x[t, u] = features
            lab = y.copy()

            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                for seed in SEEDS:
                    out[split + "_" + mode + str(seed)] = train(
                        x, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                    )[t, u]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
