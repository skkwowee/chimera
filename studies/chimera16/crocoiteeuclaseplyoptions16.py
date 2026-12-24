"""Compare timing and pair allocation changes, preserving the original player ordering."""

import numpy as np
from crocoiteeuclasehankoptions16 import inputs as reference
from crocoiteeuclaseplywall16 import read, store


def inputs():
    p, m, f, prior = reference()
    z = read("late", store)
    a = read("allocate", store)
    for key in ["i", "u", "v", "y"]:
        np.testing.assert_array_equal(p[key], a[key])
    i = p["i"]

    def options(k):
        ref = dict(prior(k))
        for tag in ["lead", "now", "far", "mix"]:
            yield tag, ref[tag]
        for tag in ["feet", "joint", "nav", "focus", "wrong", "closing"]:
            yield tag, z[k + tag + "chain"][i] * p[k + "now"]
        mass = z[k + "focuschain"][i]
        for tag in ["route", "closing", "now", "wrong", "old", "both", "flags", "cue", "fake"]:
            yield "pair" + tag, mass * a[k + tag]
        yield "blend", 0.5 * (ref["lead"] + mass * a[k + "now"])

    return p, m, f, options
