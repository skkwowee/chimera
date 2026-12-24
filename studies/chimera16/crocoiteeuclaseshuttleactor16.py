"""Predict the first CT to start, conditional on initiation, without observing the tap."""

import numpy as np
from crocoiteeuclaseshuttlelaw16 import data, folds, read, store, weave
from crocoiteeuclaseweavechoice16 import gpu, solve
from scipy.special import softmax


def options(s):
    stat = s["stat"]
    yield "route", stat[:, :, [0, 1, 5]]
    yield "space", stat
    x = s["rates"]
    yield "pace", np.dstack([stat, x[:, :, :4]])
    yield "look", np.dstack([stat, x[:, :, 4:]])
    base = np.dstack([stat, x])
    yield "move", base
    yield "wrong", np.dstack([stat, s["wrong"]])
    yield "gaze", np.dstack([base, s["gaze"]])
    yield "other", np.dstack([base, s["other"]])
    yield "sound", np.dstack([base, s["gaze"], s["cue"]])
    yield "fake", np.dstack([base, s["gaze"], s["fake"]])


def main():
    b, *_ = data()
    h = read("data", weave)
    s = read("access", store)
    n = int(h["size"])
    r = h["r"]
    live = s["live"]
    y = s["who"][:, None] == np.arange(5, 10)
    out = {}
    for tag, x in options(s):
        for name, mask in [("ever", s["who"] >= 0), ("soon", s["delay"] <= 256)]:
            i = np.flatnonzero(mask & (live.sum(1) > 1))
            if tag == "space":
                print(name, len(i), len(np.unique(r[i])))
            a = gpu(x[i])
            m = gpu(live[i]).bool()
            t = gpu(y[i])
            for k, tr, te in folds(b, h["src"]):
                weights = tr[:, i] / np.bincount(r)[r[i]]
                weights *= 500 / weights.sum(1, keepdims=True)
                w = np.vstack([solve(a, m, t, part) for part in np.array_split(weights, (len(weights) + 15) // 16)])
                score = np.einsum("ijk,ik->ij", x[:n], w[te[:n]])
                out[k + name + tag] = softmax(np.where(live[:n], score, -np.inf), axis=1)
        print(tag, flush=True)
    np.savez(store("actor"), **out)


if __name__ == "__main__":
    main()
