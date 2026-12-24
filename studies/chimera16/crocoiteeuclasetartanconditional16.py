"""Learn opening hazard conditional on surviving the first half second."""

import numpy as np
from crocoiteeuclasetartanfit16 import data, designs, fit, folds, pairs, pop, read, sat, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    o = read("fit", store)
    ix, reads, h = o["ix"], o["reads"], o["h"]
    e, rev, yes, _ = pairs(a)
    e, rev = e[ix], rev[ix]
    early = a["yes"][reads] & (a["dt"][reads] <= 32)
    order = np.argsort(h, kind="stable")
    trues = yes[ix] & (a["dt"][reads[h]] > 32)
    out = {}
    for tag, x in designs(a, f, z, e, rev, read("ray", pop)):
        if tag not in ["prior", "cover", "pressure", "wrong", "lag", "context"]:
            continue
        for k, tr, te in folds(b, a["src"][reads]):
            out[k + tag] = fit(x[order], trues[order], h[order], a["r"][reads], tr & ~early, te)[np.argsort(order)]
        print(tag, flush=True)
    np.savez(store("conditional"), **out)


if __name__ == "__main__":
    main()
