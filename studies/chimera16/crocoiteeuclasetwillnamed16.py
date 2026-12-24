"""Fit a pre-contact candidate hazard on realized pairs and evaluate all directed triples."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, read, weave
from crocoiteeuclasetwillstate16 import store


def options(z, a):
    edge = a["edge"]
    pair = a["pair"]
    base = np.c_[z["state"][pair, :5], z["state"][pair, 5], z["now"][pair, :2]]
    role = a["role"]
    yield "space", np.c_[base, role[:, :4]]
    root = np.c_[base, role]
    yield "nav", root
    for tag in ["now", "old", "fixed", "moved"]:
        yield tag, np.c_[root, z[tag][edge]]
    yield "wrong", np.c_[root, z["now"][edge[a["swap"]]]]
    yield "swap", np.c_[base, role[a["swap"]], z["now"][edge[a["swap"]]]]
    for tag in ["sound", "other"]:
        yield tag, np.c_[root, z["now"][edge], z[tag][edge]]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    a = read("rescue", store)
    i = h["i"][a["pair"]]
    train = np.flatnonzero(a["actual"])
    rnd = h["r"][i[train]]
    n = sum(i < int(h["size"]))
    out = {}
    for name, x in options(z, a):
        for k, tr, te in folds(b, h["src"]):
            w = tr[:, i[train]] / np.bincount(rnd)[rnd]
            w *= 500 / w.sum(1, keepdims=True)
            c = fit(x[train], a["y"][train], w, 10)
            val = np.empty(n, "f")
            for start in range(0, n, 25000):
                ix = slice(start, min(n, start + 25000))
                coef = c[te[i[ix]]]
                val[ix] = expit(coef[:, 0] + (x[ix] * coef[:, 1:]).sum(1))
            out[k + name] = val
        print(name, flush=True)
    np.savez(store("named"), **out)


if __name__ == "__main__":
    main()
