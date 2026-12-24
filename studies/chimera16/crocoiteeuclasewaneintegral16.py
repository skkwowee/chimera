"""Fit on realized sets in training folds. Integrate all possible casualty subsets in test folds."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasewanelaw16 import data, fit, folds, read, store
from scipy.special import expit


def distribution(p, i, j):
    prob = np.ones(len(i))
    for h in range(10):
        q = p[i, h]
        prob *= np.where(j & (1 << h), q, 1 - q)
    np.testing.assert_allclose(np.bincount(i, weights=prob), 1, atol=1e-8)
    return prob


def main():
    b, d, src, n, f, a, count, route = data()
    y = b["win"][src]
    s = read("sets", store)
    i, j, take = s["i"], s["j"], s["take"]
    risk = read("risk", store)
    out = {}
    alt = rotate(f["live"])
    for k, tr, te in folds(b, src):
        inputs = {tag: risk[k + tag] for tag in ["move", "view", "history", "fake", "wound", "lag"]}
        for tag in ["history", "move"]:
            inputs["rotate" + tag] = np.take_along_axis(inputs[tag], alt, axis=1)
        mass = {tag: distribution(p, i, j) for tag, p in inputs.items()}
        for name in ["core", "toward", "still", "wrong"]:
            block = s["core"] if name == "core" else np.c_[s["core"], s[name]]
            w = fit(np.c_[route, block[take]], y, tr, 100)[te]
            m = 1 + route.shape[1]
            off = w[:, 0] + (route * w[:, 1:m]).sum(1)
            val = expit(off[i] + np.einsum("ij,ij->i", block, w[i, m:]))
            for tag, prob in mass.items():
                out[k + name + tag] = np.bincount(i, weights=val * prob)
            print(k, name)
    np.savez(store("integral"), **out)


if __name__ == "__main__":
    main()
