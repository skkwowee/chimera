"""Partially pool first and second shooters, retaining a separate reply clock."""

import numpy as np
from crocoiteeuclaseemberrace16 import features
from crocoiteeuclasefoamanswer16 import ALLOW, ROLE, SPLITS, clock, data, gpu, load, solve, store

KINDS = ("shared", "sensors", "early", "late")


def design(f, name):
    x = features(f, "response")
    if name == "shared":
        return x
    return np.dstack(
        [f["state"], f["action"], f["edge"], f["geometry"][:, :, :7], f["aimhelp"], f["react"], f["motion"], f["sense"]]
    )


def main():
    b, _, _, _ = load()
    f = data()
    r, j = np.where(f["y"] & f["keep"][:, None])
    t = (f["times"][r, 0] - 1) // 32
    out = {}
    for name in KINDS:
        x = design(f, name)
        k = x.shape[-1]
        if name in ("early", "late"):
            row = np.flatnonzero(f["keep"] & ((f["times"][:, 0] > 32) if name == "late" else True))
            y = f["y"][row] & (f["times"][row, :1] <= 32 if name == "early" else True)
            mask = f["mask"][row]
            a = gpu(x[row])
        else:
            first = np.flatnonzero(f["keep"])
            row = np.r_[first, r]
            mask = np.vstack([f["mask"][first], f["mask"][r] & ALLOW[j]])
            y = np.vstack([f["y"][first], f["follow"][r]])
            z = x[row]
            after = np.broadcast_to((np.arange(len(row)) >= len(first))[:, None, None], (*mask.shape, 1))
            aux = np.zeros((*mask.shape, 9))
            aux[len(first) :, :, :3] = ROLE[j, :, :3]
            aux[len(first) :, :, 3:6] = clock(t)[:, None, :]
            aux[len(first) :, :, 6:] = clock(t)[:, None, :1] * ROLE[j, :, :3]
            a = gpu(np.dstack([z, after * 3, z[:, :, 1:] * after * 0.5, aux]))
            del aux, z
        m, h = gpu(mask), gpu(y)
        for split in SPLITS:
            tr = b[split + "_tr"][:, row]
            w = np.vstack(
                [solve(a, m, h, part).cpu().numpy()[:, :, 0] for part in np.array_split(tr, (len(tr) + 2) // 3)]
            )
            key = split + "_" + name
            out[key] = w[:, :k].copy()
            if name in ("early", "late"):
                continue
            w[:, 0] += 3 * w[:, k]
            w[:, 1:k] += 0.5 * w[:, k + 1 : -9]
            out[key + "_after"] = np.c_[w[:, :k], w[:, -9:]]
        print(name)
        del a, m, h
    np.savez(store("joint"), **out)


if __name__ == "__main__":
    main()
