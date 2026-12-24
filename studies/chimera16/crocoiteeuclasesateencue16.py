"""Test source-specific event flags and turn changes over identical pair features."""

import numpy as np
from crocoiteeuclasesateenstage16 import data, inputs, pop, read, store, train, weave


def options(a, f, z):
    base = dict(inputs(a, f))["motion"]
    d = z["delta"]
    state = np.c_[base, z["wall"][:, 1], d, f["past"][f["sender"]]]
    for name, index in [("cue", np.arange(len(d))), ("swap", z["other"])]:
        pulse = z["burst"][index]
        yield name, np.c_[state, z["full"][index], pulse, pulse * d[:, None]]


def run(tag):
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", store)
    out = {}
    train(b, a, dict(options(a, f, z))[tag], tag, out)
    np.savez(store(tag), **out)


if __name__ == "__main__":
    run("cue")
