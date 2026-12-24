"""Decompose post-kill training by round inclusion, density and observation time."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasekeelpool16 import block, data, folds, loom, read, relay
from crocoiteeuclasekeelpool16 import store as keel
from crocoiteeuclasevanesector16 import OUT
from scipy.special import expit


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def inputs(n, a, f):
    z = read("anchor", loom)
    at = read("access", keel)
    grid = dict(
        live=f["live"],
        age=n["age"],
        path=a["route"],
        equipment=a["gear"],
        kit=a["kit"],
        active=np.zeros_like(f["live"]),
        progress=np.zeros_like(f["live"], int),
    )
    g = dict(block(grid, n["x"][:, -1], read("ray", relay)))
    h = dict(block(at, z["x"][:, -1], z))
    return at, g, h


def learn(x, y, r, tr, te, test):
    w = tr / np.bincount(r)[r]
    w *= 500 / w.sum(1, keepdims=True)
    coef = fit(x, y, w, 3)[te]
    return expit(coef[:, 0] + (test * coef[:, 1:]).sum(1))


def groups(r):
    order = np.argsort(r, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(r[order])) + 1)


def samples(r, i):
    size = np.bincount(r[i], minlength=r.max() + 1)
    chunks = groups(r)
    active = [c for c in chunks if size[r[c[0]]]]
    yield "all", np.arange(len(r))
    yield "same", np.concatenate(active)
    yield "before", i
    for tag, step in [("first", 0), ("last", -1)]:
        yield tag, np.array([c[step] for c in chunks])
    print("oversample", sum(size[r[c[0]]] > len(c) for c in active), len(active), len(chunks))
    for seed in range(12):
        rng = np.random.default_rng(160001 + seed)
        rows = [rng.permutation(c) for c in chunks]
        yield "thin" + str(seed), np.concatenate([np.resize(c, size[r[c[0]]]) for c in rows if size[r[c[0]]]])
        yield "one" + str(seed), np.array([c[0] for c in rows])
        yield "four" + str(seed), np.concatenate([c[:4] for c in rows])


def main():
    b, d, src, n, f, a, count, route = data()
    at, g, h = inputs(n, a, f)
    i = at["i"]
    r = n["r"]
    y = b["win"][src]
    old = read("pool", keel)
    out = {}
    for name, ix in samples(r, i):
        if name.startswith("thin"):
            np.testing.assert_array_equal(np.sort(r[ix]), np.sort(r[i]))
        for k, tr, te in folds(b, src):
            prob = learn(g["core"][ix], y[ix], r[ix], tr[:, ix], te[i], h["core"])
            if name == "all":
                np.testing.assert_allclose(prob, old[k + "core0p30"][len(r) :], atol=1e-6)
                kill = learn(h["core"], y[i], r[i], tr[:, i], te[i], h["core"])
                np.testing.assert_allclose(kill, old[k + "core10p30"][len(r) :], atol=1e-6)
                out[k + "kill"] = kill
            out[k + name] = prob
        print(name)
    np.savez(store("sample"), **out)


if __name__ == "__main__":
    main()
