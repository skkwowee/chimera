"""Test within-player action changes against identical roles, poses and roster."""

import numpy as np
from crocoiteeuclasebobbindata16 import data, folds, read, store
from crocoiteeuclasehingeduel16 import expit, fit


def options(f):
    space = f["space"]
    yield "space", space
    for tag in ["motion", "prior", "wrong"]:
        yield tag, np.c_[space, f[tag]]
    current = np.c_[space, f["motion"], f["danger"]]
    yield "risk", current
    for tag in ["now", "old", "swap"]:
        yield tag, np.c_[current, f[tag]]
    gaze = np.c_[current, f["now"]]
    for tag in ["cue", "other"]:
        yield tag, np.c_[gaze, f[tag]]
    yield "history", np.c_[gaze, f["prior"], f["old"]]


def tasks(t):
    for k, dt in [("advance", 64), ("sent", 64), ("death", 128), ("reply", 96)]:
        yield k, t[k] <= dt, t["ally"] if k == "reply" else t["j"] >= 0


def predict(x, y, r, tr, te, keep, pen=10):
    w = tr[:, keep] / np.bincount(r[keep])[r[keep]]
    w *= 500 / w.sum(1, keepdims=True)
    coef = fit(x[keep], y[keep], w, pen)[te]
    return expit(coef[:, 0] + (coef[:, 1:] * x).sum(1))


def main():
    b, *_ = data()
    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    i = t["i"]
    out = {}
    for tag, x in options(f):
        for k, tr, te in folds(b, o["src"][i]):
            for name, y, mask in tasks(t):
                out[k + tag + name] = predict(x, y, o["r"][i], tr, te, mask)
        print(tag, flush=True)
    np.savez(store("predict"), **out)


if __name__ == "__main__":
    main()
