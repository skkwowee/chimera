"""Transfer first-hit prediction to duel direction through training-fold conversion probabilities."""

import numpy as np
from crocoiteeuclasesateenduel16 import designs, expit, fit
from crocoiteeuclasetartanfit16 import data, folds, pairs, pop, read, store, weave


def predict(x, y, r, idx, tr, te, pen=20):
    w = tr[:, idx] / np.bincount(r[idx])[r[idx]]
    w *= 500 / w.sum(1, keepdims=True)
    coef = fit(x[idx], y[idx], w, pen)
    out = np.empty(len(r))
    for start in range(0, len(r), 18000):
        s = slice(start, start + 18000)
        c = coef[te[s]]
        out[s] = expit(c[:, 0] + (x[s] * c[:, 1:]).sum(1))
    return out, coef


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("hit", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i]
    left, right = z["gun"][e], z["gun"][rev]
    first = left < right
    dt = np.minimum(left, right)
    exchange = (left != right) & (dt <= 128)
    known = exchange & (dt <= a["dt"][i])
    mark = np.where(known, np.where(first, 1.0, -1.0), 0)
    opts = dict(designs(a, f, e, rev))
    recent = z["gunpast"][e] - z["gunpast"][rev]
    full = np.c_[opts["history"], recent]
    out = {}
    for k, tr, te in folds(b, a["src"][i]):
        for tag, x in [("direction", opts["history"]), ("damage", full), ("support", np.c_[opts["support"], recent])]:
            out[k + tag] = predict(x, y, r, yes, tr, te)[0]
        strike = predict(full, first, r, exchange, tr, te)[0]
        out[k + "strike"] = strike
        lethal = predict(full, first, r, yes & known, tr, te)[0]
        anyhit = (z["all"][e] != z["all"][rev]) & (np.minimum(z["all"][e], z["all"][rev]) <= 128)
        generic = predict(full, z["all"][e] < z["all"][rev], r, anyhit, tr, te)[0]
        out[k + "mix"] = (strike + out[k + "damage"]) / 2
        for name, base in [("rich", full), ("lean", opts["base"])]:
            _, coef = predict(np.c_[base, mark], y, r, yes, tr, te)
            linear = coef[te, 0] + np.einsum("ij,ij->i", coef[te, 1:-1], base)
            plus = expit(linear + coef[te, -1])
            minus = expit(linear - coef[te, -1])
            for label, p in [("hit", strike), ("lethal", lethal), ("all", generic)]:
                out[k + name + label] = minus + p * (plus - minus)
        print(k, flush=True)
    np.savez(store("duel"), **out)


if __name__ == "__main__":
    main()
