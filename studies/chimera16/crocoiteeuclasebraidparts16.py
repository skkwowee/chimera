"""Separate clear geometry, aim and their interaction. Control wrong target on the same team."""

import numpy as np
from crocoiteeuclasebraidfit16 import data, designs, folds, predict, read, spool, store


def variants(o, f, h):
    pair = dict(designs(o, f, h))["pair"]
    a = h["cover"]
    yield "pair", pair
    yield "angle", np.c_[pair, a[:, 1]]
    yield "clear", np.c_[pair, a[:, 0]]
    yield "both", np.c_[pair, a[:, :2]]
    yield "seen", np.c_[pair, a[:, :3]]
    yield "open", np.c_[pair, a[:, [0, 2]]]
    yield "identity", np.c_[pair, a[:, 0], h["wrong"][:, 1]]
    yield "fake", np.c_[pair, h["wrong"][:, 0], a[:, 1]]
    yield "static", np.c_[pair, h["stale"][:, :2]]
    yield "cover", np.c_[pair, a]
    yield "blind", np.c_[pair, a[:, 1], a[:, 3]]


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    i = f["i"]
    r = o["r"][i]
    out = {}
    for name, x in variants(o, f, h):
        for k, tr, te in folds(b, o["src"][i]):
            for target, y in dict(reply=f["reply"], lost=h["lost"], safe=h["safe"]).items():
                out[k + name + target] = predict(x, y, r, tr, te, r >= 0, 5)
        print(name, flush=True)
    np.savez(store("parts"), **out)


if __name__ == "__main__":
    main()
