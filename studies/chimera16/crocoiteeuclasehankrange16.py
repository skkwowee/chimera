"""Does the observer's aim line up on a nearby enemy or merely any exposed opponent?"""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, read, store, weave
from crocoiteeuclaselumenfield16 import rotate


def designs(h, z):
    x = dict(risk(h, z))["now"]
    i, u, v = h["i"], h["u"], h["v"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def peak(a):
        return np.maximum.reduceat(a, start)

    def both(a):
        return np.c_[peak(a * (u < 5)), peak(a * (u >= 5))]

    near = z["state"][:, 4]
    alt = rotate(h["x"][:, -1, :, 0] > 0)
    key = i * 100 + u * 10 + v
    wrong = near[np.searchsorted(key, i * 100 + u * 10 + alt[i, v])]
    a = z["now"][:, 2]
    for tag, w, f in [
        ("near", near, a),
        ("alt", wrong, a),
        ("swap", near, z["wrong"][:, 2]),
        ("still", near, z["fixed"][:, 2]),
        ("clear", near, z["now"][:, 4]),
    ]:
        yield tag, np.c_[x, both(w * f)]
    yield "range", np.c_[x, both(near)]
    yield "joint", np.c_[x, both(near), both(near * a)]
    yield "mutual", np.c_[x, both(near * a), both(near * z["now"][:, 7])]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    r = h["r"]
    n = int(h["size"])
    out = {}
    for name, x in designs(h, z):
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            for t in [32, 64, 128]:
                c = fit(x, h["dt"] < t, w, 10)[te[:n]]
                out[k + name + str(t)] = expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))
        print(name, flush=True)
    np.savez(store("range"), **out)


if __name__ == "__main__":
    main()
