"""Fit branch values from training casualties. Integrate over all nine cases at inference."""

import numpy as np
from crocoiteeuclasewanelaw16 import S, data, fit, folds, losses, read, store
from scipy.special import expit


def blocks(count, reach, version):
    s = np.broadcast_to(S, (len(count), 9, 2))
    erase = s >= count[:, None]
    if version == "single":
        s = (s > 0) * 1.0
        erase = s >= count[:, None]
    base = np.concatenate([s, erase], 2)
    if version == "slack":
        margin = reach[:, 0, None]
        base = np.concatenate([base, (erase[:, :, 0] * margin)[:, :, None], (s[:, :, 0] * margin)[:, :, None]], 2)
    return base


def main():
    b, d, src, n, f, a, count, route = data()
    future = read("reach", store)
    y = b["win"][src]
    out = {}
    for h in (64, 128, 256):
        state = losses(f, h) @ np.array([3, 1])
        for version in ["single", "multi", "slack"] if h == 128 else ["multi"]:
            block = blocks(count, future["toward" + str(h // 64)], version)
            x = np.c_[route, block[np.arange(len(src)), state]]
            for k, tr, te in folds(b, src):
                w = fit(x, y, tr, 100)[te]
                prefix = 1 + route.shape[1]
                off = w[:, 0] + (w[:, 1:prefix] * route).sum(1)
                p = expit(off[:, None] + np.einsum("ijk,ik->ij", block, w[:, prefix:]))
                out[k + version + str(h)] = p
                if version == "multi":
                    # Hypothetical CT elimination while bomb active. T losses can leave a defuse race.
                    out[k + "terminal" + str(h)] = np.where(S[:, 1] >= count[:, 1, None], 1.0, p)
        print(h)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
