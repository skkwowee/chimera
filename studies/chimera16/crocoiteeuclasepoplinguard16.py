"""Transfer the exact same victim side valuation to placebo projections."""

import numpy as np
import pandas as pd
from crocoiteeuclasepoplinvalue16 import data, expit, fit, folds, read, store, weave
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    a = read("data", weave)
    z = read("value", store)
    s = read("sequence", store)
    pseudo = read("pseudo", store)
    t = read("field", store)
    h = t["h"]
    r = a["r"]
    x = a["rich"]
    sign = np.where(t["j"] < 5, 1, -1)
    event = np.bincount(h, sign * t["y"][:, 3])
    rows = []
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        coef = fit(np.c_[x, event], a["win"], w, 3)[te]
        base = coef[:, 0] + (coef[:, 1:-1] * x).sum(1)
        delta = expit(base[h] + coef[h, -1] * sign) - expit(base[h])
        p = {"warp": z[k + "warp"]}
        for name in ["wrong", "lag", "linedrift", "now"]:
            q = pseudo[k + name] if name in ["wrong", "lag"] else s[k + name][:, 2]
            pred = (expit(base) + np.bincount(h, q * delta))[: len(src)]
            if name in ["linedrift", "now"]:
                np.testing.assert_allclose(pred, z[k + "deathside" + name], atol=1e-7)
            p[name] = (p["warp"] + pred - z[k + "deathsidenow"]).clip(0, 1)
        vals = {name: ((q - z["y"]) ** 2)[:, None] for name, q in p.items()}
        tests = [("linedrift", tag) for tag in ["wrong", "lag", "warp"]] + [("wrong", "warp"), ("lag", "warp")]
        for scope, mask in [("all", n["r"] >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplinguard.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
