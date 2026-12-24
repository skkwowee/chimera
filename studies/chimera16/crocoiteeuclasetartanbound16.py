"""Offline information diagnostic. Future outcomes in named oracle arms only, never for deployment."""

import numpy as np
from crocoiteeuclasesateenprice16 import calico, data, expit, fit, folds, pop, read, weave
from crocoiteeuclasetartanjoint16 import models
from crocoiteeuclasetartanlink16 import bank, pairs, store


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    anchor = read("value", pop)
    helper = read("help", calico)
    bundle = bank()
    wide = read("wide", store)
    control = read("control", store)
    hit = read("hit", store)
    e, rev, yes, _ = pairs(a)
    i = a["i"]
    j = i[e]
    sign = np.where(a["v"] < 5, 1, -1)
    event = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0)
    early = a["dt"] <= 32
    trade = a["reply"] <= 128
    r = a["r"]
    x = a["rich"]
    actual = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    dt = hit["gun"]
    known = (dt[e] != dt[rev]) & (np.minimum(dt[e], dt[rev]) <= a["dt"][j])
    prior = read("prior", store)
    out = dict(y=a["win"][: len(src)])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        rate = np.bincount(helper["edge"], helper[k + "motion"], minlength=len(i))
        warp = anchor[k + "warp"]
        q = bundle[2][k + "focusearly"]
        p = dict(models(a, k, bundle, wide, control))["blend"]
        coef = fit(np.c_[x, event, event * early, event * trade], a["win"], w, 3)[te]
        base = coef[:, 0] + (x * coef[:, 1 : x.shape[1] + 1]).sum(1)
        cost = coef[:, 1 + x.shape[1] :]
        effects = []
        for window in ["early", "late"]:
            delta = cost[:, 0].copy()
            if window == "early":
                delta += cost[:, 1]
            logit = base[i] + sign * delta[i]
            plain = expit(logit)
            gain = expit(logit + sign * cost[i, 2]) - plain
            effects.append(plain + rate * gain - expit(base[i]))
            if window == "early":
                truecost = np.where(early[i], plain + trade[i] * gain, 0.0)
            else:
                truecost += np.where(~early[i], plain + trade[i] * gain, 0.0)
        forecast = np.bincount(i, q * effects[0] + p * effects[1])
        values = {"forecast": forecast}
        mass = q + p
        values["event"] = forecast * a["yes"] / np.bincount(i, mass)
        real = np.where(early[i], q, p)
        effect = np.where(early[i], effects[0], effects[1])
        values["clock"] = np.bincount(i, real * effect) * a["yes"] / np.bincount(i, real)
        direction = real[e] / (real[e] + real[rev])
        for tag, share in [("pair", direction), ("strike", np.where(known, dt[e] < dt[rev], direction))]:
            values[tag] = np.bincount(j, yes * (share * effect[e] + (1 - share) * effect[rev]))
        for gap in [1, 8, 16, 32]:
            precursor = known & (np.minimum(dt[e], dt[rev]) + gap <= a["dt"][j])
            share = np.where(precursor, dt[e] < dt[rev], direction)
            values["lead" + str(gap)] = np.bincount(j, yes * (share * effect[e] + (1 - share) * effect[rev]))
        for label in ["direct"] + [
            kind + str(gap) for kind in ["oracle", "integrated", "occurs"] for gap in [0, 1, 8, 16]
        ]:
            share = np.where(yes, prior[k + label], 0)
            values[label] = np.bincount(j, yes * (share * effect[e] + (1 - share) * effect[rev]))
        values["winner"] = np.bincount(i, actual * effect)
        values["trade"] = np.bincount(i, actual * (truecost - expit(base[i])))
        for tag, val in values.items():
            out[k + tag] = (expit(base) + val)[: len(src)]
            out[k + "adjust" + tag] = (warp + (val - forecast)[: len(src)]).clip(0, 1)
    np.savez(store("bound"), **out)


if __name__ == "__main__":
    main()
