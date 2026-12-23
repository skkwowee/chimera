"""Counterfactual survivor spacing and local numbers at the original snapshot."""

import numpy as np
from crocoiteeuclaseagatecover16 import BITS, MASK, OUT, centered, load, rotate

FILE = OUT / "crocoiteeuclaseagaterange-local.npz"


def features(x, keep):
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    pair = x * keep[:, :, None] * keep[:, None, :]
    ally = pair * same
    rival = pair * ~same
    support = ally.max(2)
    threat = rival.max(2)
    local = ally.sum(2) - rival.sum(2)
    size = keep.reshape(-1, 2, 5).sum(2).clip(1)

    def balance(x):
        total = x.reshape(-1, 2, 5).sum(2) / size
        return total[:, 0] - total[:, 1]

    def peak(x):
        total = x.reshape(-1, 2, 5).max(2)
        return total[:, 0] - total[:, 1]

    return np.stack(
        [
            balance(threat),
            balance(support),
            balance(threat * (1 - support)),
            balance(threat * local),
            peak(threat * (1 - support)),
            balance((rival.sum(2) - 1).clip(0)),
        ],
        1,
    )


def main():
    b, z, d, _ = load()
    with np.load(MASK) as f:
        n, m = f["n"], f["m"]
    keep = b["alive"][n] & (BITS[m] == 0)
    u = z["x"][b["s"], 4, :, :3]
    dist = np.linalg.norm(u[:, :, None] - u[:, None], axis=-1)
    out = {}
    perm = rotate(b["alive"])
    for key, scale in (("long", 3200), ("far", 6400), ("broad", 2400), ("wrong", 1600)):
        x = np.exp(-dist / scale) * (1 - np.eye(10))
        if key == "wrong":
            x = x[np.arange(len(x))[:, None, None], perm[:, :, None], perm[:, None, :]]
        out[key + "_state"] = features(x, b["alive"]).astype("f")
        v = np.empty((len(n), 6))
        for ix in np.array_split(np.arange(len(n)), 1 + len(n) // 20000):
            v[ix] = features(x[n[ix]], keep[ix])
        out[key] = centered(n, m, v)
        print(key, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
