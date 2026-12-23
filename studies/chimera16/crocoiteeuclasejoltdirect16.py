"""Refit round winner directly using the same multi-clock weighting."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS
from crocoiteeuclasefoamroster16 import drift, ledger, models, sets
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasejoltside16 import SPLITS, load, store
from scipy.special import expit


def weights(ids):
    _, ix, n = np.unique(ids, return_inverse=True, return_counts=True)
    return 1 / n[ix]


def main():
    b, z, d, _ = load()

    with np.load(store("pool")) as a:
        v = {k[3:]: np.concatenate([a[str(t) + "_" + k[3:]] for t in DELAYS]) for k in a if k.startswith("64_")}
    source = np.tile(np.arange(len(b["s"])), len(DELAYS))
    delay = np.repeat(DELAYS, len(b["s"]))
    rid = z["r"][b["s"]][source].astype(np.int64)
    read = rid * 10**7 + z["t"][b["s"]][source] + 32 + delay
    rows = np.flatnonzero(v["live"])
    single = delay[rows] == 192
    w = weights(read[rows])
    g = rid[rows]
    wt = dict(single=single.astype(float), pool=w, round=w / np.bincount(g, weights=w)[g], away=w * (~single))
    count = ledger(b, z)
    with np.load(drift("data")) as f:
        f = dict(f)
    with np.load(drift("clock")) as c:
        c = dict(c)
    with np.load(drift("stream")) as h:
        h = dict(h)
    base = []
    for t in DELAYS:
        s, a = next((x, y) for tag, x, y in models(f, c, h, t) if tag == "flags")
        shape = next(x for tag, x in sets(b, z, c, t, count) if tag == "shape")
        base.append(np.c_[s, shape, a])
    base = np.vstack(base)
    out = {}
    for name, x in (
        ("shape", base),
        ("guard", np.c_[base, v["geometry"], v["link"], v["guard"]]),
        ("wrong", np.c_[base, v["geometry"], v["wrong"], v["guard"]]),
    ):
        target = x[delay == 192]
        for mode, w in wt.items():
            if name == "wrong" and mode != "round":
                continue
            for split in SPLITS:
                tr = b[split + "_tr"][:, source[rows]] * w
                tr *= single.sum() / tr.sum(1, keepdims=True)
                beta = fit(x[rows], b["win"][source[rows]], tr, 100)
                a = beta[b[split + "_te"].argmax(0)]
                out[split + "_" + name + "_" + mode] = expit(a[:, 0] + (a[:, 1:] * target).sum(1))
            print(name, mode)
    np.savez(store("direct"), **out)


if __name__ == "__main__":
    main()
