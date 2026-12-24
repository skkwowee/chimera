"""Equalize training loss mass, vary which postplant wounds contribute."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasequiverland16 import OUT, panel
from crocoiteeuclasequiverland16 import store as quiver
from crocoiteeuclasequivernet16 import SPLITS, designs
from scipy.special import expit


def store(k):
    return OUT / ("crocoiteeuclaserelay" + k + "-local.npz")


def masks(a, ids):
    r, t, first, g, v = [a[k][ids] for k in ("r", "tick", "first", "g", "v")]

    def earliest(keys):
        ix = np.lexsort((t, keys))
        mask = np.zeros(len(t), bool)
        mask[ix[np.unique(keys[ix], return_index=True)[1]]] = True
        return mask

    def thin(ticks):
        out = np.zeros(len(t), bool)
        seen = {}
        for i in np.argsort(t):
            if t[i] - seen.get(r[i], -100000) >= ticks:
                seen[r[i]] = t[i]
                out[i] = True
        return out

    def equal(m):
        return m / np.bincount(r, weights=m)[r].clip(1)

    allrows = np.ones(len(t))
    same = np.isin(r, r[first])
    directed = r * 100 + g * 10 + v
    pair = r * 100 + np.minimum(g, v) * 10 + np.maximum(g, v)
    yield "opening", first
    yield "first", earliest(r)
    yield "same", equal(same)
    yield "balanced", equal(allrows)
    yield "pair", equal(earliest(pair))
    yield "directed", equal(earliest(directed))
    yield "second", equal(thin(64))
    yield "spaced", equal(thin(128))
    yield "pool", allrows


def predict(x, y, tr, te, pen):
    w = fit(x, y, tr, pen)[te]
    return expit(w[:, 0] + (x * w[:, 1:]).sum(1))


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(quiver("land")) as a, np.load(quiver("field")) as f, np.load(quiver("net")) as net:
        ids = np.flatnonzero(a["lag"] == 0)
        h = ids[a["first"][ids]]
        y = net["y"][ids, 0]
        i = q[a["i"][ids]]
        options = designs(f)
        out = dict(h=h, y=net["y"][h, 0])
        for tag, m in masks(a, ids):
            print(tag, np.count_nonzero(m), m.sum(), flush=True)
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, i] * m.astype(float)
                tr = tr / tr.sum(1, keepdims=True) * 1000
                for name in ("roster", "range", "cover"):
                    x = options[name][ids]
                    for pen in (10, 40, 100):
                        out[k + tag + "_" + name + str(pen)] = predict(x, y, tr, b[k + "te"][:, i].argmax(0), pen)[
                            a["first"][ids]
                        ]
    np.savez(store("weight"), **out)


if __name__ == "__main__":
    main()
