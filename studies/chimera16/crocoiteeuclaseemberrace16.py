"""Share slopes across two consecutive directed duels, conditional on hypothetical survivors."""

import numpy as np
from crocoiteeuclasearcbranch16 import ROLE, SPLITS, gpu, solve
from crocoiteeuclaseemberpair16 import ALLOW, load, store

MODES = {
    "base": [],
    "action": ["action"],
    "wrong": ["wrong"],
    "line": ["action", "geometry"],
    "edge": ["action", "edge"],
    "fake": ["action", "fake"],
    "response": ["action", "edge", "geometry", "react"],
}


def features(f, name):
    return np.dstack([f[k] for k in ["state", *MODES[name]]])


def main():
    b, _, _, _ = load()
    with np.load(store("pair")) as f:
        f = dict(f)
    first = np.where(f["keep"])[0]
    r, c = np.where(f["y"] & f["keep"][:, None])
    row = np.r_[first, r]
    mask = np.vstack([f["mask"][first], f["mask"][r] & ALLOW[c]])
    y = np.vstack([f["y"][first], f["follow"][r]])
    assert not y[~mask].any()
    aux = np.pad(ROLE[c, :, :3], ((len(first), 0), (0, 0), (0, 0)))
    after = np.broadcast_to((np.arange(len(row)) >= len(first))[:, None, None], (*mask.shape, 1))
    out = {}
    for name in MODES:
        raw = features(f, name)[row]
        size = raw.shape[2]
        x = gpu(np.dstack([raw, after * 3, raw[:, :, 1:] * after * 0.5, aux]))
        for split in SPLITS:
            tr = b[split + "_tr"][:, row]
            w = np.vstack(
                [
                    solve(x, gpu(mask), gpu(y), part).cpu().numpy()[:, :, 0]
                    for part in np.array_split(tr, (len(tr) + 3) // 4)
                ]
            )
            out[split + "_" + name] = w[:, :size].copy()
            w[:, 0] += 3 * w[:, size]
            w[:, 1:size] += 0.5 * w[:, size + 1 : -3]
            out[split + "_" + name + "_after"] = np.c_[w[:, :size], w[:, -3:]]
        print(name)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
