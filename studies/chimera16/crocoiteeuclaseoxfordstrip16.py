"""Ablate the state channels with common initialization and a fixed hidden width."""

import numpy as np
from crocoiteeuclaseoxfordnet16 import CORE, JOINT, data, folds, read, store, train, weave
from crocoiteeuclaseoxfordpool16 import pairs, sat


def variants(a, z):
    x = np.concatenate([z[k] for k in CORE.split()], axis=2)
    assert z["state"].shape[2] == 16
    e, rev, *_ = pairs(a)
    field = read("field", sat)
    for tag, cols in [
        ("resources", [4, 5]),
        ("gear", [5]),
        ("hp", [4]),
        ("precision", [13, 14]),
        ("stance", [12, 15]),
        ("facing", [9, 11, 13, 14]),
        ("geometry", [8, 9, 10, 11, 13, 14, 16, 17, 18]),
    ]:
        u = x.copy()
        u[:, :, cols] = 0
        yield tag, u
    old = x.copy()
    old[:, :, 13:15] = np.stack([field["align"][e, -2], field["align"][rev, -2]], axis=1)
    yield "old", old
    other = x.copy()
    alt = field["other"]
    other[:, :, 13:15] = np.stack([field["align"][alt[e], -1], field["align"][alt[rev], -1]], axis=1)
    yield "other", other


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("features", store)
    r = a["r"][z["read"]]
    out = {}
    for tag, x in variants(a, z):
        for k, tr, te in folds(b, a["src"][z["read"]]):
            out[k + tag] = np.mean(
                [train(x, z, r, tr, te, JOINT, seed, steps=(50,))[50] for seed in (29, 190, 464)], axis=0
            )
        print(tag, flush=True)
    np.savez(store("strip"), **out)


if __name__ == "__main__":
    main()
