"""Competing first responses half a second after a postplant kill."""

import numpy as np
from crocoiteeuclasebobbinpredict16 import data, folds, predict, read
from crocoiteeuclasebobbinpredict16 import store as bob
from crocoiteeuclaseweavedata16 import OUT

NAMES = ["return", "death", "away", "closer", "quiet"]


def store(k):
    return OUT / ("crocoiteeuclasebatiste" + k + "-local.npz")


def labels(t):
    # Ties go to kills before motion. Quiet means none before round end or 96 ticks.
    clock = np.c_[t["reply"], t["death"], t["retreat"], t["advance"]]
    first = clock.min(1)
    return np.where(first <= 96, clock.argmin(1), 4), first


def designs(f):
    x = f["space"]
    yield "space", x
    yield "prior", np.c_[x, f["prior"]]
    yield "wrong", np.c_[x, f["wrong"]]
    motion = np.c_[x, f["motion"]]
    yield "move", motion
    z = np.c_[motion, f["danger"]]
    yield "risk", z
    yield "freeze", np.c_[z, f["old"]]
    yield "swap", np.c_[z, f["swap"]]
    now = np.c_[z, f["now"]]
    yield "now", now
    yield "cue", np.c_[now, f["cue"]]
    yield "other", np.c_[now, f["other"]]


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    i = t["i"]
    r = o["r"][i]
    keep = t["ally"]
    y, dt = labels(t)
    out = dict(y=y, dt=dt)
    print(np.bincount(y[keep & o["core"][i]]), flush=True)
    for tag, x in designs(f):
        for k, tr, te in folds(b, o["src"][i]):
            raw = np.column_stack([predict(x, y == h, r, tr, te, keep, 10) for h in range(len(NAMES))])
            out[k + tag] = raw / raw.sum(1, keepdims=True)
        print(tag, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
