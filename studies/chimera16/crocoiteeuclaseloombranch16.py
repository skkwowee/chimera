"""Model first loss timing then two-sided losses and linked exchanges, integrating over order."""

import numpy as np
from crocoiteeuclasecantprobe16 import flint
from crocoiteeuclasecantprobe16 import store as cant
from crocoiteeuclaseflintpose16 import read
from crocoiteeuclaseflintteam16 import designs, folds, relay, summary
from crocoiteeuclaseloomlabel16 import data, store
from crocoiteeuclaserelayweight16 import fit, predict
from scipy.special import expit


def blocks(n, f):
    p = read("probe", flint)
    m = read("probe", cant)
    ray = read("ray", relay)
    x = dict(designs(read("pair", relay), n, f))["cue"]
    yield "base", x
    for tag in ["one", "eight", "reverse", "swap"]:
        p["both"] = m[tag]
        z = next(block for name, block in summary(p, ray, n) if name == "both")
        yield tag, np.c_[x, z]


def main():
    b, d, src, n, f, a, count, route = data()
    q = read("label", store)
    any_loss = q["step"] <= 128
    early = q["step"] <= 64
    both = q["both"]
    linked = q["linked"]
    out = {}
    for tag, x in blocks(n, f):
        for k, tr, te in folds(b, src):
            name = k + tag
            out[name + "any"] = predict(x, any_loss, tr, te, 200)
            out[name + "early"] = predict(x, early, tr & any_loss, te, 120)
            out[name + "link"] = predict(x, linked, tr, te, 180)
            out[name + "double"] = predict(x, both, tr, te, 180)
            out[name + "cond"] = predict(x, both, tr & any_loss, te, 120)
            w = fit(np.c_[x, early], both, tr & any_loss, 100)[te]
            off = w[:, 0] + (x * w[:, 1:-1]).sum(1)
            out[name + "timed"] = expit(off[:, None] + w[:, -1, None] * np.arange(2))
            out[name + "share"] = predict(x, linked, tr & both, te, 80)
        print(tag)
    np.savez(store("branch"), **out)


if __name__ == "__main__":
    main()
