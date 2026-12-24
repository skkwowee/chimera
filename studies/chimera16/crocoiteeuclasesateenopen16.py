"""Model delayed encounters when a static wall currently separates the pair and projection opens it."""

import numpy as np
from crocoiteeuclasecalicofight16 import expit, fit, pairs
from crocoiteeuclasesateenstage16 import data, folds, pop, read, store, weave


def inputs(a, f, z, e, rev, ray):
    def both(x):
        return np.c_[np.minimum(x[e], x[rev]), np.maximum(x[e], x[rev])]

    s = f["sender"]
    state = np.c_[f["space"][s[e], 1:4], f["near"][e], both(np.c_[f["focus"], f["space"][s, 4:7], f["move"][s, 0]])]
    yield "base", state

    def pattern(x):
        return np.c_[x[e] | x[rev], x[e] & x[rev]]

    now = np.c_[state, pattern(ray["drift"])]
    yield "path", now
    late = read("lag", pop)
    for tag, line in [("lag", late["lag"]), ("wrong", ray["wrong"]), ("back", late["reverse"])]:
        yield tag, np.c_[now, pattern(line)]
    prior = np.c_[now, both(np.c_[z["wall"][:, :3], z["speed"][:, 1], z["delta"], f["past"][s]])]
    yield "prior", prior
    for tag, idx in [("cue", np.arange(len(s))), ("swap", z["other"])]:
        yield tag, np.c_[prior, both(np.c_[z["full"][idx], z["burst"][idx]])]
    yield "cover", np.c_[prior, both(f["assist"][s, :2])]
    helper = f["assist"][s, :2]
    from crocoiteeuclaselumenfield16 import rotate

    h, p = f["h"], f["j"]
    live = np.zeros((len(a["r"]), 10), bool)
    live[h, p] = True
    slots = np.full(live.shape, -1)
    slots[h, p] = np.arange(len(h))
    alt = rotate(live)
    other = slots[a["i"], alt[a["i"], a["u"]]]
    assert (other >= 0).all()
    yield "rotated", np.c_[prior, both(f["assist"][other, :2])]
    other_pressure = np.bincount(f["receiver"], f["focus"] * f["clear"])[f["receiver"]] - f["focus"] * f["clear"]
    yield "enemy", np.c_[prior, both(other_pressure)]
    yield "team", np.c_[prior, both(helper + f["assist"][other, :2])]


def main():
    b, d, src, n, _ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", store)
    ray = read("ray", pop)
    e, rev, yes, _ = pairs(a)
    i = a["i"][e]
    u, v = a["u"][e], a["v"][e]
    blocked = ~(f["clear"][e] | f["clear"][rev] | a["smoke0"][i, u, v] | a["smoke0"][i, v, u])
    opening = (ray["drift"][e] | ray["drift"][rev]).any(1)
    ix = np.flatnonzero(blocked & opening)
    r = a["r"][i[ix]]
    y = (yes & (a["dt"][i] > 32))[ix]
    out = dict(ix=ix, y=y)
    for tag, x in inputs(a, f, z, e[ix], rev[ix], ray):
        for k, tr, te in folds(b, a["src"][i[ix]]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            coef = fit(x, y, w, 10)[te]
            out[k + tag] = expit(coef[:, 0] + (x * coef[:, 1:]).sum(1))
    np.savez(store("open"), **out)


if __name__ == "__main__":
    main()
