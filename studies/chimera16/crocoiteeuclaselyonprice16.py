"""Reprice nine outcomes while exactly preserving the incumbent under old masses."""

import numpy as np
from crocoiteeuclaselyonlink16 import bank, data, folds, generate, read, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclasesateenprice16 import fit, pop
from scipy.special import expit


def branch(a, early, late, rate, n):
    i = a["i"]
    cols = []
    for q in (early, late):
        for side in (1, -1):
            p = q * ((a["v"] < 5) == (side == 1))
            for factor in (1 - rate, rate):
                cols.append(np.bincount(i, p * factor)[:n])
    x = np.array(cols).T
    prob = np.c_[1 - x.sum(1), x]
    assert prob.min() > -1e-6
    return prob


def fields(x, event, fast, returned, tag):
    base = np.c_[event, event * fast, event * returned]
    if tag == "plain":
        return base
    t, c = x[:, 0], x[:, 1]
    no_t = (t == 1) & ((event > 0) | returned)
    no_c = (c == 1) & ((event < 0) | returned)
    return np.c_[base, no_t, no_c, event * (t - c), event * x[:, 9], returned, returned * (t - c), returned * x[:, 9]]


def price(a, w, te, tag):
    x = a["rich"]
    event = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0.0)
    features = fields(x, event, a["dt"] <= 32, a["reply"] <= 128, tag)
    coef = fit(np.c_[x, features], a["win"], w, 3)[te, 1 + x.shape[1] :]
    levels = [np.zeros(len(x))]
    for fast in [True, False]:
        for side in [1.0, -1.0]:
            for reply in [False, True]:
                q = fields(x, np.full(len(x), side), np.full(len(x), fast), np.full(len(x), reply), tag)
                levels.append((coef * q).sum(1))
    return np.array(levels).T


def anchor(p, offset, warp):
    lo = -50 - np.abs(offset).max(1)
    hi = -lo
    for _ in range(38):
        mid = (lo + hi) / 2
        up = (expit(mid[:, None] + offset) * p).sum(1) < warp
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    values = expit(((lo + hi) / 2)[:, None] + offset)
    err = np.abs((p * values).sum(1) - warp).max()
    print("recovery", err, flush=True)
    assert err < 1e-7
    return values


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    pack = bank()
    incumbent = read("value", pop)
    r = a["r"]
    n = len(src)
    out = dict(y=a["win"][:n])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        warp = incumbent[k + "warp"]
        models = {tag: branch(a, q, p, u, n) for tag, q, p, u in generate(a, k, pack)}
        out[k + "warp"] = warp
        for tag in ["plain", "context"]:
            offset = price(a, w, te, tag)[:n]
            values = anchor(models["tartan"], offset, warp)
            for name, prob in models.items():
                out[k + tag + name] = (prob * values).sum(1)
        print(k, flush=True)
    np.savez(path("price"), **out)


if __name__ == "__main__":
    main()
