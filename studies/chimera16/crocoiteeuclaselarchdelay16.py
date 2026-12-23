"""Predict support at >500 ms with earlier support counted as a negative."""

import numpy as np
from crocoiteeuclaselarchtrace16 import DATA, OUT, SPLITS, features, fit, load, torch

FILE = OUT / "crocoiteeuclaselarchdelay-local.npz"


def labels(a):
    return dict(late=a["cover"] & (a["support"] > 32), early=a["cover"] & (a["support"] <= 32))


def main():
    b, z, d, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q = a["q"]
    x = features(b, z, a)
    design = {k: x[k] for k in ("base", "fresh", "wrong", "old", "shot")}
    design["pair"] = np.c_[a["base"], a["move"], a["recent"]]
    design["rotate"] = np.c_[design["pair"], a["wrong"]]
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for key, y in labels(a).items():
            for name, v in design.items():
                out[split + "_" + key + "_" + name] = fit(
                    v[:, None],
                    np.ones((len(q), 1), bool),
                    y[:, None],
                    tr,
                    te,
                    penalty=8,
                    independent=True,
                    iterations=30,
                    limit=1.25,
                )[:, 0]
            print(split, key, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
