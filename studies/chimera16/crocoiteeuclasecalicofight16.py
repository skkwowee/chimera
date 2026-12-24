"""Condition on the unordered pair. Learn duel direction without assuming both players saw each other."""

import numpy as np
from crocoiteeuclasecalicoblend16 import data, folds, pop, read, store, weave
from crocoiteeuclasehingeduel16 import expit, fit


def pairs(a):
    i, u, v = a["i"], a["u"], a["v"]
    ids = np.full((len(a["r"]), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    e = np.flatnonzero(u < 5)
    rev = ids[i[e], v[e], u[e]]
    assert (rev >= 0).all()
    chosen = (a["actor"][i] == u) & (a["victim"][i] == v)
    return e, rev, chosen[e] | chosen[rev], chosen[e]


def features(a, f, e, rev):
    h = f["sender"]
    base = np.c_[f["space"][h, 1:], f["move"][h]]

    def gap(x):
        return x[e] - x[rev]

    yield "base", gap(base)
    focus = f["focus"]
    clear = f["clear"]
    now = np.c_[gap(base), gap(np.c_[focus, clear, focus * clear]), f["near"][e], f["space"][h[e], 3]]
    yield "now", now
    rays = read("ray", pop)
    for tag, line in [("motion", rays["drift"]), ("lag", read("lag", pop)["lag"]), ("wrong", rays["wrong"])]:
        x = gap(np.c_[line[:, :2].mean(1) * focus, line[:, 2:].mean(1) * focus, line.mean(1)])
        yield tag, np.c_[now, x]
        if tag == "motion":
            yield "cue", np.c_[now, x, gap(np.c_[f["cue"][h], f["past"][h]])]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i[yes]]
    out = {}
    for tag, x in features(a, f, e, rev):
        for k, tr, te in folds(b, a["src"]):
            w = tr[:, i[yes]] / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            coef = fit(x[yes], y[yes], w, 20)[te[i]]
            out[k + tag] = expit(coef[:, 0] + (x * coef[:, 1:]).sum(1))
    np.savez(store("fight"), **out)


if __name__ == "__main__":
    main()
