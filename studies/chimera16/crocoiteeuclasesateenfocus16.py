"""Add aim precision and braking of the candidate shooter to immediate and delayed races."""

import numpy as np
from crocoiteeuclasesateenstage16 import data, inputs, pop, read, store, train, weave


def options(a, f):
    z = read("field", store)
    base = dict(inputs(a, f))["motion"]
    align = z["align"]
    speed = z["speed"]

    def detail(t):
        aim = align[:, t]
        stop = (speed[:, t] < 0.28).astype(float)
        return np.c_[aim, stop, stop * aim.max(1), aim.max(1) * f["clear"], z["wall"][:, t] * aim.max(1)]

    now = np.c_[base, detail(-1)]
    yield "focus", now
    yield "old", np.c_[base, detail(-2)]
    yield "other", np.c_[base, detail(-1)[z["other"]]]


def run(key):
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    train(b, a, dict(options(a, f))[key], key, out)
    np.savez(store(key), **out)


if __name__ == "__main__":
    run("focus")
