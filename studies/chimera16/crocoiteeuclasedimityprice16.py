"""Transfer the exact same victim side valuation to placebo projections."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityfan16 import store as dimity
from crocoiteeuclasepoplinvalue16 import expit, fit, folds, read, store, weave


def main():
    b, d, src, n, f, *_ = data()
    a = read("data", weave)
    z = read("value", store)
    s = read("sequence", store)
    pseudo = read("victim", dimity)
    pseudo.update(read("hold", dimity))
    t = read("field", store)
    h = t["h"]
    r = a["r"]
    x = a["rich"]
    sign = np.where(t["j"] < 5, 1, -1)
    event = np.bincount(h, sign * t["y"][:, 3])
    out = dict(y=z["y"])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        coef = fit(np.c_[x, event], a["win"], w, 3)[te]
        base = coef[:, 0] + (coef[:, 1:-1] * x).sum(1)
        delta = expit(base[h] + coef[h, -1] * sign) - expit(base[h])
        p = {"warp": z[k + "warp"]}
        for name in [
            "shape",
            "joint",
            "source",
            "target",
            "apart",
            "held",
            "back",
            "fixed",
            "cross",
            "linedrift",
            "now",
        ]:
            q = pseudo[k + name] if name not in ["linedrift", "now"] else s[k + name][:, 2]
            pred = (expit(base) + np.bincount(h, q * delta))[: len(src)]
            if name in ["linedrift", "now"]:
                np.testing.assert_allclose(pred, z[k + "deathside" + name], atol=1e-7)
            p[name] = (p["warp"] + pred - z[k + "deathsidenow"]).clip(0, 1)
        out.update({k + tag: prob for tag, prob in p.items()})
        print(k, flush=True)
    np.savez(dimity("price"), **out)


if __name__ == "__main__":
    main()
