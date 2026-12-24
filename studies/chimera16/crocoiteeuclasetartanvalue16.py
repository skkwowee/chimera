"""Marginalize over all ordered first deaths, horizon and trade, holding prices fixed."""

import numpy as np
from crocoiteeuclasesateenjudge16 import replace
from crocoiteeuclasesateenprice16 import calico, data, expit, fit, folds, pop, read, weave
from crocoiteeuclasetartanjoint16 import models
from crocoiteeuclasetartanlink16 import bank, pairs, sat, store


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    anchor = read("value", pop)
    helper = read("help", calico)
    ref = read("price", sat)
    bundle = bank()
    wide = read("wide", store)
    control = read("control", store)
    duel = read("duel", store)
    e, rev, *_ = pairs(a)
    i = a["i"]
    sign = np.where(a["v"] < 5, 1, -1)
    event = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0)
    early = a["dt"] <= 32
    trade = a["reply"] <= 128
    r = a["r"]
    x = a["rich"]
    out = dict(y=a["win"][: len(src)])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        rate = np.bincount(helper["edge"], helper[k + "motion"], minlength=len(i))
        warp = anchor[k + "warp"]
        out[k + "warp"] = warp
        scenarios = {}
        earlyp = bundle[2][k + "focusearly"]
        for tag, p in models(a, k, bundle, wide, control):
            scenarios[tag] = (earlyp, p)
            if tag == "blend":
                for key in ["damage", "richhit", "strike", "support"]:
                    direction = duel[k + key]
                    cases = replace(earlyp, e, rev, direction), replace(p, e, rev, direction)
                    scenarios[key] = cases
                    if key == "richhit":
                        scenarios["half"] = ((earlyp + cases[0]) / 2, (p + cases[1]) / 2)
        for name, design in [("plain", event[:, None]), ("trade", np.c_[event, event * early, event * trade])]:
            coef = fit(np.c_[x, design], a["win"], w, 3)[te]
            base = coef[:, 0] + (x * coef[:, 1 : x.shape[1] + 1]).sum(1)
            cost = coef[:, 1 + x.shape[1] :]
            effects = []
            for window in ["early", "late"]:
                delta = cost[:, 0].copy()
                if name == "trade" and window == "early":
                    delta += cost[:, 1]
                logit = base[i] + sign * delta[i]
                price = expit(logit)
                if name == "trade":
                    price += rate * (expit(logit + sign * cost[i, 2]) - price)
                effects.append(price - expit(base[i]))
            for tag, (q, p) in scenarios.items():
                val = np.bincount(i, q * effects[0] + p * effects[1])[: len(src)]
                if tag == "race":
                    baseline = val
                out[k + name + tag] = (warp + expit(base[: len(src)]) + val - anchor[k + "deathsidenow"]).clip(0, 1)
                out[k + name + "matched" + tag] = (warp + val - baseline).clip(0, 1)
            np.testing.assert_allclose(out[k + name + "race"], ref[k + name + "focus"], atol=1e-8)
        print(k, flush=True)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
