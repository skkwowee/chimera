"""Isolate the first-victim forecast, and contrast with a separately fitted timing and trade branch."""

import numpy as np
from crocoiteeuclasearlesfit16 import data, folds, path, read, weave
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclaselyonlink16 import bank
from crocoiteeuclaseoxfordpool16 import tar
from crocoiteeuclasesateenprice16 import fit, pop
from scipy.special import expit


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    seq = read("sequence", pop)
    anchor = read("value", pop)
    ref = read("value", tar)
    pack = bank()
    z = shares()
    r = a["r"]
    i = a["i"]
    x = a["rich"]
    n = len(src)
    h = f["h"]
    sign = np.where(f["j"] < 5, 1.0, -1.0)
    first = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0.0)
    edge = sign[f["receiver"]]
    out = dict(y=a["win"][:n])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        death = np.bincount(h, sign * f["y"][:, 3], minlength=len(r))
        for mode, marks in [
            ("victim", death[:, None]),
            ("firearm", first[:, None]),
            ("trade", np.c_[first, first * (a["dt"] <= 32), first * (a["reply"] <= 128)]),
        ]:
            coef = fit(np.c_[x, marks], a["win"], w, 3)[te]
            base = coef[:, 0] + (x * coef[:, 1 : 1 + x.shape[1]]).sum(1)
            cost = coef[:, 1 + x.shape[1] :]
            if mode == "victim":
                change = expit(base[h] + sign * cost[h, 0]) - expit(base[h])
                for tag in ["now", "linedrift"]:
                    pred = expit(base) + np.bincount(h, change * seq[k + tag][:, 2], minlength=len(r))
                    np.testing.assert_allclose(pred[:n], anchor[k + "deathside" + tag], atol=1e-8)
                    out[k + tag] = pred[:n]
            for tag, q, p, rate in scenarios(a, k, pack, z):
                total = expit(base)
                for prob, fast in [(q, True), (p, False)]:
                    shift = cost[:, 0].copy()
                    if mode == "trade" and fast:
                        shift += cost[:, 1]
                    logit = base[i] + edge * shift[i]
                    after = expit(logit)
                    if mode == "trade":
                        after += rate * (expit(logit + edge * cost[i, 2]) - after)
                    total += np.bincount(i, prob * (after - expit(base[i])))
                out[k + mode + tag] = total[:n]
                if tag == "tartan" and mode == "trade":
                    np.testing.assert_allclose(
                        (anchor[k + "warp"] + total[:n] - out[k + "now"]).clip(0, 1), ref[k + "tradeblend"], atol=1e-8
                    )
            print(k, mode, flush=True)
    np.savez(path("price"), **out)


if __name__ == "__main__":
    main()
