"""Estimate probability of sufficient lead conditional on the pair meeting the target."""

import numpy as np
from crocoiteeuclasefilamentfit16 import data, expit, fit, folds, labels, read, store, weave
from crocoiteeuclasefilamentpair16 import features


def reaction(h, z):
    now = next(x for name, x in features(h, z) if name == "now")
    focus = z["now"][:, :2]
    past = z["old"][:, :2]
    fixed = z["fixed"][:, :2]
    turn = focus - fixed
    slide = fixed - past
    yield "prior", np.c_[now, past]
    yield "turn", np.c_[now, turn]
    yield "move", np.c_[now, slide]
    yield "full", np.c_[now, turn, slide]
    for key in ["sound", "other"]:
        cue = z[key].astype(float)
        reverse = cue[:, [2, 3, 0, 1, 6, 7, 4, 5]]
        change = np.repeat(turn, 2, axis=1)
        for direction, q in [("opp", reverse), ("self", cue)]:
            yield key + direction, np.c_[now, turn, slide, change * q[:, :4], change * q[:, 4:]]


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
    for tag, x in reaction(h, z):
        for k, tr, te in folds(b, h["src"]):
            event = i[win]
            w = tr[:, event] / np.bincount(r[event])[r[event]]
            w *= 500 / w.sum(1, keepdims=True)
            for lead in [64]:
                c = fit(x[win], h["dt"][event] >= lead, w, 5)[te[i[apply]]]
                out[k + tag + str(lead)] = expit(c[:, 0] + (c[:, 1:] * x[apply]).sum(1))
        print(tag, flush=True)
    np.savez(store("react"), **out)


if __name__ == "__main__":
    main()
