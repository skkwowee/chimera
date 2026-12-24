"""Split the residual state by round end and let the first tap compete with a kill."""

import numpy as np
from crocoiteeuclasefilamentfit16 import data, expit, fit, folds, read, risk, store, weave


def model(x, h, state, w, te, n):
    def prob(y, mask):
        ww = w[:, mask].copy()
        ww *= 500 / ww.sum(1, keepdims=True)
        c = fit(x[mask], y[mask], ww, 10)[te[:n]]
        return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

    ids = np.unique(state)
    active = (state == 1) | (state == 2)
    p = prob(active, state >= 0) if active.any() else np.zeros(n)
    t = prob(state == 1, active) if active.any() else np.zeros(n)
    remain = 1 - p
    mass = {1: p * t, 2: p * (1 - t)}
    free = ~active
    for key in ids[ids > 2]:
        z = prob(state == key, free)
        mass[key] = remain * z
        remain = remain * (1 - z)
        free = free & (state != key)
    mass[0] = remain
    probs = np.column_stack([mass[i] for i in ids])
    np.testing.assert_allclose(probs.sum(1), 1)
    block = state[:, None] == ids[None, 1:]
    c = fit(np.c_[x, block], h["win"], w, 3)[te[:n]]
    off = c[:, 0] + (c[:, 1 : 1 + x.shape[1]] * x[:n]).sum(1)
    price = expit(off[:, None] + np.c_[np.zeros(n), c[:, 1 + x.shape[1] :]])
    return (probs * price).sum(1), probs


def main():
    b, d, src, n0, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    f = read("fit", store)
    e = read("end", store)
    r = h["r"]
    n = int(h["size"])
    np.testing.assert_array_equal(n0["age"], e["age"][:n])
    x = dict(risk(h, z))["now"]
    out = {}
    for tag in ["plain", "terminal", "clock", "touch", "both", "attempt"]:
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            val, p = model(x, h, e[tag], w, te, n)
            if tag == "plain":
                np.testing.assert_allclose(p, f[k + "nowmass"], atol=1e-6)
                np.testing.assert_allclose(val, (p * f[k + "nowprice"]).sum(1), atol=1e-6)
            out[k + tag] = val
            out[k + tag + "mass"] = p
        print(tag, flush=True)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
