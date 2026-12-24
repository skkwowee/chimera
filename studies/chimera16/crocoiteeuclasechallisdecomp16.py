"""Keep the value model fixed and vary only the post-kill distribution."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, load, masks, read, score, store, train
from crocoiteeuclasesergeisolate16 import uniform
from crocoiteeuclasevoilefuture16 import spool


def allocations(g, z, c, k):
    l, r = c["left"], c["right"]
    h = g["h"]

    def mix(name, orient):
        q = z[k + name][:, 2].copy()
        mass = q[l] + q[r]
        q[l] = mass * c[k + orient][:, 2]
        q[r] = mass - q[l]
        return q

    p = mix("now", "now")
    yield "matched", p
    yield "flat", uniform(g, p)
    yield "balanced", np.bincount(h, p)[h] / np.bincount(h)[h]
    yield "raw", z[k + "now"][:, 2]
    for tag in ["motion", "swap", "old"]:
        yield tag, mix(tag, tag)
        yield tag + "raw", z[k + tag][:, 2]
        yield tag + "orient", mix("now", tag)
        yield tag + "pair", mix(tag, "now")
    for tag, name in [("help", "nowhelp"), ("cue", "nowcue"), ("damage", "damage")]:
        yield tag, mix(name, tag)


def main():
    b, *_ = data()
    a, o, g, z, c, ix, r, y, h, x, test, matched, old = load()
    ref = read("base", store)
    past = read("apply", spool)
    out = dict(y=y)
    for k, tr, held in masks(b, a, o, ix):
        out[k + "prior"] = past[k + "basechain"][ix]
        out[k + "priorD"] = past[k + "basedirect"][ix]
        out[k + "oldhalf"] = ref[k + "oldhalf"]
        out[k + "direct"] = ref[k + "direct"]
        coef = train(np.c_[a["rich"], matched], a["win"], a["r"], tr, held)
        for tag, q in allocations(g, z, c, k):
            p = score(coef, x, test, h, q)
            out[k + tag] = p
            out[k + tag + "half"] = 0.5 * (p + ref[k + "direct"])
        np.testing.assert_allclose(out[k + "matchedhalf"], ref[k + "matchedhalf"])
        print(k, flush=True)
    np.savez(store("decomp"), **out)


if __name__ == "__main__":
    main()
