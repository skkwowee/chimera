"""Decompose crossfire features. Keep the first sixteen fields fixed."""

import numpy as np
from crocoiteeuclaseioliterace16 import FILE as BASE
from crocoiteeuclaseioliterace16 import OUT, SEEDS, SPLITS, dataset, fit, torch

FILE = OUT / "crocoiteeuclaseiolitelane-local.npz"
ADDED = dict(angles=[16, 17], friendly=[18], health=[19], enemy=[20, 21], velocity=[22], alignment=[23])
MODES = (*ADDED, "shift", "static", "lane", "react")


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    x = c["x_lane"]
    for name, cols in ADDED.items():
        v = c["x_react"].copy()
        v[..., cols] = x[..., cols]
        c["x_" + name] = v
    v = x.copy()
    v[..., 10:16] = 0
    c["x_static"] = v
    live = c["live"]
    rotation = np.broadcast_to(np.arange(4), live.shape)
    for shift in (3, 2, 1):
        choice = (np.arange(4) + shift) % 4
        rotation = np.where(live & live[:, choice], choice, rotation)
    v = x.copy()
    v[..., 16:] = x[np.arange(len(x))[:, None], rotation, 16:]
    c["x_shift"] = v
    out = {}
    with np.load(BASE) as a:
        for mode in MODES:
            for split in SPLITS:
                key = split + "_" + mode
                if mode in ("lane", "react"):
                    out[key] = a[key]
                else:
                    out[key] = np.mean([fit(c, split, mode, seed) for seed in SEEDS], 0)
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
