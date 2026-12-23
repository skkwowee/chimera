"""Combine combat survival and conditional motion, preserving state coherence."""

import numpy as np
from crocoiteeuclasejointlaw16 import NET, ROOT, pack
from crocoiteeuclasejointmove16 import FILE as MOVE

FILE = ROOT / "crocoiteeuclasejointmix-local.npz"


def probabilities(a, b, split):
    key = split + "_"
    motion = b[key + "full"].astype(float)
    second = b[key + "repeat"].astype(float)
    dead = a[key + "full"][:, 4].astype(float)

    def switch(p):
        return np.where(a["near"], 1 - p[:, 2:4], p[:, 2:4])

    def combine(p):
        return 0.5 * (switch(p) + p[:, :2])

    pred = dict(
        motion=combine(motion), separate=switch(motion), level=motion[:, :2], ensemble=combine(0.5 * (motion + second))
    )
    for name in ("minimal", "still", "route"):
        pred[name] = combine(b[key + name])
    return {k: (p * (1 - dead[:, None]), dead) for k, p in pred.items()}


def main():
    with np.load(NET) as a, np.load(MOVE) as b:
        for k in ("q", "s", "k", "j", "u", "future", "near", "order"):
            np.testing.assert_array_equal(a[k], b[k])
        out = {k: a[k] for k in ("s", "q", "j")}
        for split in ("strict", "teams", "maps"):
            for mode, (p, h) in probabilities(a, b, split).items():
                out[split + "_" + mode] = pack(a, p, h).astype("f")
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
