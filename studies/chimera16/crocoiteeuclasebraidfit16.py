"""Factor an actionable return into any firearm return and enough lead conditional on one."""

import numpy as np
from crocoiteeuclasebraiddata16 import read, spool, store
from crocoiteeuclasespooltrade16 import data, folds, options, predict


def designs(o, f, h):
    base = dict(options(o, f))
    yield "now", base["now"]
    x = np.c_[base["damage"], f["risk"]]
    yield "pair", x
    yield "shape", np.c_[x, h["shape"]]
    for name in ["cover", "stale", "wrong"]:
        yield name, np.c_[x, h[name]]
    yield "all", np.c_[x, h["shape"], h["cover"], f["cues"]]


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    risk = read("trade", spool)
    y = f["reply"]
    i = f["i"]
    r = o["r"][i]
    out = {}
    for name, x in designs(o, f, h):
        for k, tr, te in folds(b, o["src"][i]):
            prefix = k + name
            for target, obs in dict(reply=y, late=h["late"], lost=h["lost"], safe=h["safe"]).items():
                out[prefix + target] = predict(x, obs, r, tr, te, r >= 0, 5)
            if name == "now":
                np.testing.assert_allclose(out[prefix + "reply"], risk[k + "nowreply"], atol=1e-6)
            for pen in [10, 100]:
                cond = predict(x, h["late"], r, tr, te, y, pen)
                out[prefix + "time" + str(pen)] = cond
                out[prefix + "joint" + str(pen)] = cond * out[prefix + "reply"]
            out[prefix + "survive"] = out[prefix + "reply"] * predict(x, h["safe"], r, tr, te, y, 100)
        print(name, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
