"""Refit pair-level conversion and reply hazards by event clock, without selecting future pairs at inference."""

import numpy as np
from crocoiteeuclasefilamentpair16 import features
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, read, weave
from crocoiteeuclasetwillstate16 import ply, store


def fields(h, z):
    aim = read("aim", ply)
    rev = aim["rev"]
    i, u, v = h["i"], h["u"], h["v"]
    mat = np.zeros((len(h["r"]), 10, 10))
    mat[i, v, u] = aim["route"]
    gap = mat[i, :, u].copy()
    gap[np.arange(len(i)), v] = 0
    lateral = np.c_[gap.max(1), gap.sum(1)]
    motion = next(x for tag, x in features(h, z) if tag == "motion")
    root = np.c_[motion, z["state"][:, :4], aim["route"], aim["route"][rev], z["allow"]]
    sight = np.c_[root, z["now"]]
    team = np.c_[sight, z["help"], lateral]
    yield "space", root
    yield "sight", sight
    yield "team", team
    yield "false", np.c_[root, z["wrong"], z["fake"], lateral]
    yield "cue", np.c_[team, z["sound"]]
    yield "other", np.c_[team, z["other"]]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    s = read("state", store)
    i, u, v = h["i"], h["u"], h["v"]
    r = h["r"]
    n = int(h["size"])
    win = (s["state"][i] > 0) & (u == s["a"][i]) & (v == s["v"][i])
    rev = read("aim", ply)["rev"]
    pair = (u < 5) & (win | win[rev])
    out = {}
    for tag, x in fields(h, z):
        for k, tr, te in folds(b, h["src"]):
            for when, ready in [("short", s["early"]), ("long", ~s["early"])]:
                for name, mask, y, ix in [
                    ("return", win & z["allow"], s["reply"], i < n),
                    ("side", pair, s["state"] == 1, (i < n) & (u < 5)),
                ]:
                    selected = np.flatnonzero(mask & ready[i])
                    rows = i[selected]
                    w = tr[:, rows] / np.bincount(r[rows])[r[rows]]
                    w *= 500 / w.sum(1, keepdims=True)
                    c = fit(x[selected], y[rows], w, 20)
                    logits = c[te[i[ix]], 0] + (c[te[i[ix]], 1:] * x[ix]).sum(1)
                    value = expit(logits)
                    if name == "return":
                        value *= z["allow"][ix]
                    out[k + tag + when + name] = value
        print(tag, flush=True)
    np.savez(store("reply"), **out)


if __name__ == "__main__":
    main()
