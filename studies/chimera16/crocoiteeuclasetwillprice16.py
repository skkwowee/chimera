"""Estimate round value for every timing, killer side and reply combination, training folds only."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, read, weave
from crocoiteeuclasetwillstate16 import store


def blocks():
    # Residual then short T no/yes, short CT no/yes, long T no/yes, long CT no/yes.
    y = np.arange(9)
    t = (y > 0) & (((y - 1) // 2) % 2 == 0)
    ct = (y > 0) & ~t
    reply = (y > 0) & (y % 2 == 0)
    early = (y > 0) & (y <= 4)
    yield "plain", np.c_[t, ct]
    yield "timed", np.c_[t, ct, early & t, early & ct]
    yield "trade", np.c_[t, ct, reply & t, reply & ct]
    yield "full", np.c_[t, ct, early & t, early & ct, reply & t, reply & ct]
    yield "saturated", np.eye(9)[:, 1:]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    s = read("state", store)
    state = s["state"]
    code = np.where(state > 0, 1 + 4 * (~s["early"]) + 2 * (state == 2) + s["reply"], 0)
    r = h["r"]
    n = int(h["size"])
    print(np.bincount(code[:n]))
    out = dict(code=code[:n])
    for base, x in risk(h, z):
        if base not in ["base", "now"]:
            continue
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            for tag, block in blocks():
                c = fit(np.c_[x, block[code]], h["win"], w, 3)[te[:n]]
                off = c[:, 0] + (c[:, 1 : 1 + x.shape[1]] * x[:n]).sum(1)
                out[k + base + tag] = expit(off[:, None] + c[:, 1 + x.shape[1] :] @ block.T)
        print(base, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
