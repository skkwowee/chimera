"""Separate local health, equipment, stance and speed, using uniform and teammate controls."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplywall16 import store


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    base = dict(risk(h, z))["now"]
    n = int(h["size"])
    r = h["r"]
    yes, t, *_ = labels(h)
    g = read("support", store)
    x = h["x"].astype(float)
    live = x[:, -1, :, 0] > 0
    speed = np.linalg.norm(x[:, -1, :, 2:5] - x[:, 0, :, 2:5], axis=-1) / 128
    stats = np.stack([x[:, -1, :, 0] / 100, h["gear"], h["kit"], x[:, -1, :, 7], speed], 2)

    def avg(s):
        return (stats[:, s] * live[:, s, None]).sum(1) / live[:, s].sum(1)[:, None]

    uniform = avg(slice(0, 5)) - avg(slice(5, 10))
    duel = g["duel"]
    out = {}
    for tag, extra in [
        ("uniform", uniform),
        ("center", duel - uniform),
        ("health", duel[:, [0]]),
        ("equipment", duel[:, 1:3]),
        ("stance", duel[:, 3:]),
        ("speed", duel[:, [4]]),
        ("hpgear", duel[:, :2]),
        ("residual", np.c_[uniform, duel - uniform]),
    ]:
        xx = np.c_[base, extra]
        for k, tr, te in folds(b, h["src"]):
            w = tr[:, yes] / np.bincount(r[yes])[r[yes]]
            w *= 500 / w.sum(1, keepdims=True)
            c = fit(xx[yes], t[yes], w, 10)[te[:n]]
            out[k + tag] = expit(c[:, 0] + (c[:, 1:] * xx[:n]).sum(1))
        print(tag, flush=True)
    np.savez(store("traits"), **out)


if __name__ == "__main__":
    main()
