"""Learn exposure rates in training-only projected timing bins with two pseudo-observations."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, folds, read, store


def timebin(q):
    tick = np.where(q.any(1), q.argmax(1) + 1, 9999)
    return np.searchsorted([4, 8, 16, 24, 32, 48, 64], tick)


def main():
    b, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    g = read("fine", store)
    z = read("edge", store)
    i = t["i"][t["ally"]]
    blocked = ~g["same"][:, 0]
    y = z["y"].astype(float)
    out = {}
    for k, tr, te in folds(b, o["src"][i]):
        w = (tr & blocked).astype(float)
        assert not w[te, np.arange(len(i))].any()
        prior = (w @ y) / w.sum(1, keepdims=True)
        out[k + "constant"] = prior[te]
        for name in ["both", "back", "wrong", "old", "personal", "shooter"]:
            group = timebin(g[name])
            bank = np.eye(8)[group]
            num = w @ (bank[:, :, None] * y[:, None, :]).reshape(len(i), -1)
            prob = (num.reshape(len(w), 8, -1) + 2 * prior[:, None]) / (w @ bank + 2)[:, :, None]
            out[k + name] = prob[te, group]
    np.savez(store("bins"), **out)


if __name__ == "__main__":
    main()
