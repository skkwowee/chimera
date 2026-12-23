"""Two-second rival choice with timing and identity controls."""

import numpy as np
from crocoiteeuclasemistnet16 import DATA, OUT, SPLITS, fit, load, torch

FILE = OUT / "crocoiteeuclasemistduel-local.npz"
from crocoiteeuclasemistchain16 import features


def main():
    b, z, _, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q, p = a["q"], a["p"]
    v = features(b, z, a)
    live = b["mask"][q, p]
    y = b["y"][q, p]
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for name in ("base", "cue", "full", "wrong", "prior"):
            out[split + "_" + name] = fit(v[name], live, y, tr, te, penalty=8, iterations=30, limit=1.25)
            print(split, name, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
