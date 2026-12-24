"""Decompose the first unique firearm death into immediate and delayed ordered races."""

import numpy as np
from crocoiteeuclasecalicodirect16 import data, fit, folds, inputs, pop, read, weave
from crocoiteeuclasecalicodirect16 import store as calico


def store(k):
    return calico(k).with_name("crocoiteeuclasesateen" + k + "-local.npz")


def train(b, a, x, tag, bank):
    i = a["i"]
    y = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    np.testing.assert_array_equal(np.bincount(i, y), a["yes"])
    early = a["yes"] & (a["dt"] <= 32)
    order = np.argsort(i, kind="stable")
    for k, tr, te in folds(b, a["src"]):
        for key, target, subset in [
            ("early", y & early[i], tr),
            ("late", y & ~early[i], tr & ~early),
            ("direct", y & ~early[i], tr),
        ]:
            if key == "direct" and tag != "motion":
                continue
            p = fit(x[order], target[order], i[order], a["r"], subset, te)[np.argsort(order)]
            if key == "late":
                p *= 1 - np.bincount(i, bank[k + tag + "early"])[i]
            bank[k + tag + key] = p
            print(k, tag, key, flush=True)


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    train(b, a, dict(inputs(a, f))["motion"], "motion", out)
    np.savez(store("stage"), **out)


if __name__ == "__main__":
    main()
