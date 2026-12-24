"""Direct, factored and filtered probabilities for one-to-eight-second replay pairs."""

import numpy as np
from crocoiteeuclasehankdistill16 import filament, read, store, weave


def inputs():
    p = read("pair", store)
    m = read("mass", store)
    z = read("features", weave)
    old = read("pair", filament)
    c = read("lead", filament)
    f = read("fit", filament)
    a, b = c["forward"], c["reverse"]
    for key in ["i", "u", "v"]:
        np.testing.assert_array_equal(p[key], old[key][a])
    i = p["i"]
    np.testing.assert_array_equal(np.bincount(i, weights=p["y"]), m["y"])
    p["blocked"] = ~z["now"][a, 4:6].astype(bool).any(1)
    p["focus"] = z["now"][a, :2].max(1)
    p["event"] = old["y"][a] | old["y"][b]

    def options(k):
        mass = f[k + "nowmass"]
        raw = old[k + "now"][a] * mass[i, 1] + old[k + "now"][b] * mass[i, 2]
        lead = raw * c[k + "now64"]
        yield "raw", raw
        yield "far", raw * (p["focus"] < 0.5)
        yield "blocked", raw * p["blocked"]
        yield "lead", lead
        for tag in ["motion", "now", "old", "fixed", "moved", "wrong", "sound", "other", "any"]:
            yield tag, m[k + "nowchain"][i] * p[k + tag]
        yield "direct", m[k + "nowdirect"][i] * p[k + "now"]
        yield "route", m[k + "basechain"][i] * p[k + "now"]
        yield "mix", 0.5 * (lead + m[k + "nowchain"][i] * p[k + "now"])

    return p, m, f, options
