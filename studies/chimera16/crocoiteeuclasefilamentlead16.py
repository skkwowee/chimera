"""Estimate probability of sufficient lead conditional on the pair meeting the target."""

import numpy as np
from crocoiteeuclasefilamentfit16 import data, expit, fit, folds, labels, read, store, weave
from crocoiteeuclasefilamentpair16 import features


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    i, u, v = h["i"], h["u"], h["v"]
    yes, t, a, j = labels(h)
    r = h["r"]
    n = int(h["size"])
    key = i * 100 + u * 10 + v
    ix = np.flatnonzero(u < 5)
    rev = np.searchsorted(key, i[ix] * 100 + v[ix] * 10 + u[ix])
    np.testing.assert_array_equal(u[rev], v[ix])
    selected = yes[i[ix]] & (((u[ix] == a[i[ix]]) & (v[ix] == j[i[ix]])) | ((v[ix] == a[i[ix]]) & (u[ix] == j[i[ix]])))
    win = ix[selected]
    np.testing.assert_array_equal(i[win], np.flatnonzero(yes))
    apply = ix[i[ix] < n]
    out = dict(forward=apply, reverse=rev[i[ix] < n])
    for tag, x in features(h, z):
        if tag in ["help", "fake", "sound", "other"]:
            extra = np.zeros_like(z[tag])
            extra[ix] = z[tag][rev]
            x = np.c_[x, extra]
        for k, tr, te in folds(b, h["src"]):
            event = i[win]
            w = tr[:, event] / np.bincount(r[event])[r[event]]
            w *= 500 / w.sum(1, keepdims=True)
            for lead in [32, 64]:
                c = fit(x[win], h["dt"][event] >= lead, w, 5)[te[i[apply]]]
                out[k + tag + str(lead)] = expit(c[:, 0] + (c[:, 1:] * x[apply]).sum(1))
        print(tag, flush=True)
    np.savez(store("lead"), **out)


if __name__ == "__main__":
    main()
