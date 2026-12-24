"""Unselected grid transfer of the one-second opposing damage law and its branch values."""

import numpy as np
from crocoiteeuclasebobbindata16 import data, folds, read, store
from crocoiteeuclaseweavedata16 import events
from crocoiteeuclaseweavedata16 import store as weave
from crocoiteeuclaseweaverace16 import expit, fit, predict, risk


def labels(h):
    rr, t, a, v, _, kind, hp = events()
    legal = (kind == 0) & (hp > 0) & (a >= 0) & (a < 10) & (v >= 0) & (v < 10) & (a // 5 != v // 5)
    start = h["r"].astype(np.int64) * 10**7 + h["tick"]
    code = np.zeros(len(start), int)
    for team in range(2):
        hits = np.sort((rr * 10**7 + t)[legal & (a // 5 == team)])
        code += (1 + team) * (np.searchsorted(hits, start + 64, "right") > np.searchsorted(hits, start, "right"))
    return code


def main():
    b, *_ = data()
    h = read("data", weave)
    f = read("features", weave)
    code = labels(h)
    print("states", np.bincount(code))
    r = h["r"]
    n = int(h["size"])
    out = dict(code=code[:n])
    opts = dict(risk(h, f))
    block = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    for k, tr, te in folds(b, h["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        z = h["rich"]
        a = fit(np.c_[z, block[code]], h["win"], w, 3)[te[:n]]
        base = a[:, 0] + (a[:, 1:-3] * z[:n]).sum(1)
        out[k + "price"] = expit(base[:, None] + a[:, -3:] @ block.T)
        for tag in ["base", "now", "old", "wrong", "fixed", "sound"]:
            x = opts[tag]
            p = predict(x, code > 0, np.arange(len(r)), tr, te[:n], r, 10)
            both = predict(x, code == 3, np.flatnonzero(code > 0), tr, te[:n], r, 10)
            single = predict(x, code == 1, np.flatnonzero((code == 1) | (code == 2)), tr, te[:n], r, 10)
            mass = np.c_[1 - p, p * (1 - both) * single, p * (1 - both) * (1 - single), p * both]
            np.testing.assert_allclose(mass.sum(1), 1)
            out[k + tag] = mass
        print(k, flush=True)
    np.savez(store("grid"), **out)


if __name__ == "__main__":
    main()
