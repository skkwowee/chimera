"""Conditional probabilities of a reply by another CT or T on the first shooter."""

import numpy as np
from crocoiteeuclaseweaverace16 import data, expit, fit, folds, read, store


def features(z, tag):
    a = z["state"]
    state = np.c_[a[:, :5], a[:, 5], a[:, 6], a[:, 9], a[:, 14]]
    if tag == "base":
        return state
    x = np.c_[state, z["now"][:, :4]]
    if tag == "pair":
        return x
    if tag in ["help", "before", "fake"]:
        return np.c_[x, z[tag]]
    return np.c_[x, z["help"], z[tag]]


def response(h, z, x, w, te):
    i = h["i"]
    m = np.searchsorted(i, int(h["size"]))
    ix = te[i[:m]]
    late = w[ix, 0] + np.einsum("ij,ij->i", x[:m], w[ix, 1:-1])
    return expit(np.c_[late + w[ix, -1], late]) * z["allow"][:m, None]


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    out = {}
    sel = z["yes"] & z["allow"]
    i = h["i"][sel]
    print("possible", len(i), np.unique(h["r"][i]).size)
    for tag in ["base", "pair", "help", "before", "fake", "sound", "other"]:
        x = np.c_[features(z, tag)[sel], h["dt"][i] <= 64]
        for k, tr, _te in folds(b, h["src"]):
            weights = tr[:, i] / np.bincount(h["r"])[h["r"][i]]
            weights *= 500 / weights.sum(1, keepdims=True)
            for clock, limit in [("rolling", 128), ("fixed", 128 - h["dt"][i])]:
                out[k + tag + clock] = fit(x, h["reply"][i] <= limit, weights, 10)
        print(tag, flush=True)
    np.savez(store("reply"), **out)


if __name__ == "__main__":
    main()
