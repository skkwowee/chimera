"""Jointly allocate probability to projected openings, or no qualifying opening."""

import numpy as np
from crocoiteeuclasedimitysupport16 import fit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesateenopen16 import data, folds, inputs, pairs, pop, read, weave
from crocoiteeuclasesateenopen16 import store as sat


def store(k):
    return sat(k).with_name("crocoiteeuclasetartan" + k + "-local.npz")


def designs(a, f, z, e, rev, ray):
    opts = dict(inputs(a, f, z, e, rev, ray))
    for name in ["base", "path", "prior", "cover", "rotated", "cue", "swap"]:
        yield name, opts[name]
    s, t = f["sender"], f["receiver"]
    h, j = f["h"], f["j"]
    live = np.zeros((len(a["r"]), 10), bool)
    live[h, j] = True
    alt = rotate(live)
    slot = np.full(live.shape, -1)
    slot[h, j] = np.arange(len(j))
    other = slot[h, alt[h, j]]

    def summary(x):
        return np.c_[np.minimum(x[s[e]], x[t[e]]), np.maximum(x[s[e]], x[t[e]])]

    def pool(x, idx):
        return np.bincount(idx, x, minlength=len(h))

    def pressure(line):
        ready = f["focus"] * (line.mean(1) + f["clear"])
        return np.c_[pool(ready, s), pool(ready, t), pool(line.any(1), s)]

    q = pressure(ray["drift"])
    x = opts["cover"]
    yield "pressure", np.c_[x, summary(q)]
    yield "wrong", np.c_[x, summary(q[other])]
    yield "lag", np.c_[x, summary(pressure(read("lag", pop)["lag"]))]
    yield "reverse", np.c_[x, summary(pressure(read("lag", pop)["reverse"]))]
    team = np.bincount(2 * h + j // 5, q[:, 0])[2 * h + j // 5]
    yield "team", np.c_[x, summary(team)]
    sources = z["full"]
    yield (
        "context",
        np.c_[x, summary(q), summary(np.c_[pool(sources[:, 0] * f["focus"], s), pool(sources[:, 1] * f["focus"], s)])],
    )


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    o = read("open", sat)
    ix = o["ix"]
    e, rev, yes, _ = pairs(a)
    e, rev = e[ix], rev[ix]
    reads, h = np.unique(a["i"][e], return_inverse=True)
    order = np.argsort(h, kind="stable")
    trues = yes[ix] & (a["dt"][reads[h]] > 32)
    np.testing.assert_array_equal(trues, o["y"])
    out = dict(ix=ix, reads=reads, h=h)
    for tag, x in designs(a, f, z, e, rev, read("ray", pop)):
        for k, tr, te in folds(b, a["src"][reads]):
            out[k + tag] = fit(x[order], trues[order], h[order], a["r"][reads], tr, te)[np.argsort(order)]
        print(tag, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
