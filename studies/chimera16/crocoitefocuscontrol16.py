"""Match direct and path training and isolate loss effects from current geometry."""

import numpy as np
from crocoitepulsevalue16 import designs
from crocoiteracenet16 import ROOT, cohort, development, fit, g, labels, sample, setup, tensor, torch

FILE = ROOT / "crocoitefocuscontrol-duel-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, _, _, lag = setup(z)
    xx = designs(d, z)
    y = tensor(labels(d, z, b, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("direct", "wrong", "duel", "stale", "frozen", "resources", "history"):
            x = xx["full" if mode == "direct" else mode][cohort(z)].astype("f")
            seeds = (581, 582, 583) if mode == "direct" else (421, 422, 423)
            p = np.mean([fit(x, y, tr, te, s, mode) for s in seeds], 0)
            b[split + "_" + mode] = p[:, 14:] if mode == "direct" else p[:, :14]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
