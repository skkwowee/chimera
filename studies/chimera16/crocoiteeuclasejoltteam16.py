"""Train first-side logistic models at multiple delays, keeping series and landmarks together."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasejoltside16 import SPLITS, data, load, store
from scipy.special import expit


def designs(v):
    s = v["stock"]
    a = np.c_[s, v["activity"]]
    g = np.c_[a, v["geometry"]]
    yield "stock", s
    yield "activity", a
    yield "geometry", g
    for k in ("link", "wrong", "reverse"):
        yield k, np.c_[g, v[k]]
    for k in ("cover", "guard", "fake"):
        yield k, np.c_[g, v["link"], v[k]]


def weights(ids):
    _, ix, n = np.unique(ids, return_inverse=True, return_counts=True)
    return 1 / n[ix]


def main():
    b, z, d, _ = load()
    f = data()
    with np.load(store("pool")) as a:
        v = {k[3:]: np.concatenate([a[str(t) + "_" + k[3:]] for t in DELAYS]) for k in a if k.startswith("64_")}
    source = np.tile(np.arange(len(b["s"])), len(DELAYS))
    delay = np.repeat(DELAYS, len(b["s"]))
    rid = z["r"][b["s"]][source].astype(np.int64)
    read = rid * 10**7 + z["t"][b["s"]][source] + 32 + delay
    hit = v["hit"] & ((delay != 192) | f["keep"][source])
    rows = np.flatnonzero(hit)
    single = delay[rows] == 192
    assert single.sum() == 2440
    readwt = weights(read[rows])
    killwt = weights(read[rows] + v["t"][rows])
    groups = rid[rows]
    # Inverse number of distinct read ticks within each round.
    total = np.bincount(groups, weights=readwt)
    wt = dict(
        single=single.astype(float), pool=readwt, kill=killwt, round=readwt / total[groups], away=readwt * (~single)
    )
    print(len(rows), len(np.unique(read[rows])), len(np.unique(read[rows] + v["t"][rows])), len(np.unique(groups)))
    out = {}
    for name, x in designs(v):
        target = x[delay == 192]
        for mode, w in wt.items():
            if name not in ("stock", "link", "guard") and mode not in ("single", "pool"):
                continue
            for split in SPLITS:
                tr = b[split + "_tr"][:, source[rows]] * w
                tr *= 2440 / tr.sum(1, keepdims=True)
                beta = fit(x[rows], v["side"][rows], tr, 100)
                a = beta[b[split + "_te"].argmax(0)]
                out[split + "_" + name + "_" + mode] = expit(a[:, 0] + (a[:, 1:] * target).sum(1))
        print(name)
    np.savez(store("team"), **out)


if __name__ == "__main__":
    main()
