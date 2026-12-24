"""Separate extra rounds, temporal density and random thinning at fixed total round weight."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, load, masks, probs, score, store, train


def samples(a, r):
    grid = a["r"]
    matched = np.isin(grid, r)
    count = np.bincount(r)
    ids = np.arange(len(grid))
    chunks = np.split(np.argsort(grid, kind="stable"), np.cumsum(np.unique(grid, return_counts=True)[1])[:-1])
    yield "same", ids[matched]
    yield "core", ids[: int(a["size"])]
    yield "first", np.array([c[0] for c in chunks])
    yield "last", np.array([c[-1] for c in chunks])
    for seed in range(5):
        rng = np.random.default_rng(1029 + seed)
        perm = [rng.permutation(c) for c in chunks]
        thin = np.concatenate([np.resize(c, count[grid[c[0]]]) for c in perm if matched[c[0]]])
        np.testing.assert_array_equal(np.sort(grid[thin]), np.sort(r))
        yield "thin" + str(seed), thin
        yield "one" + str(seed), np.array([c[0] for c in perm])


def main():
    b, *_ = data()
    a, o, g, z, c, ix, r, y, h, x, test, matched, _ = load()
    out = {}
    for name, idx in samples(a, r):
        for k, tr, held in masks(b, a, o, ix):
            q = probs(k, c, z)["split"]
            for tag, design in [("direct", a["rich"]), ("joint", np.c_[a["rich"], matched])]:
                coef = train(design[idx], a["win"][idx], a["r"][idx], tr[:, idx], held)
                out[k + name + tag] = score(coef, x, test, h, q)
        print(name, len(idx), len(np.unique(a["r"][idx])), flush=True)
    np.savez(store("sample"), **out)


if __name__ == "__main__":
    main()
