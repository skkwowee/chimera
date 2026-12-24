"""Isolate source, timing, movement, sightline, and cue-type evidence under fixed initialization."""

import numpy as np
from crocoiteeuclaseavignonnet16 import BASE, JOINT, cache, data, fit, folds, read, targets, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    y = targets(a)
    z = read("field", cache)
    out = {}
    for tag in ["full", "gun", "step", "flat", "blind", "wrong", "lag", "other", "current"]:
        cue = z["signal"].copy().reshape(len(a["r"]), 6, 4)
        if tag == "gun":
            cue[:, 1::2] = 0
        if tag == "step":
            cue[:, ::2] = 0
        if tag == "flat":
            cue[:] = cue.max(2, keepdims=True)
        fields = BASE.split()
        base = []
        for name in fields:
            value = z[name]
            if tag == "blind" and name == "current":
                value = np.zeros_like(value)
            if tag in ["wrong", "lag"] and name == "motion":
                value = z[tag]
            if tag == "other" and name == "access":
                value = z["other"]
            if tag == "current" and name in ["motion", "history"]:
                value = np.zeros_like(value)
            base.append(value)
        x = np.c_[np.concatenate(base, 1), cue.reshape(len(a["r"]), -1)]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(x, y, a["r"], tr, te, JOINT, 29, (100,))[100]
        print(tag, flush=True)
    np.savez(cache("strip"), **out)


if __name__ == "__main__":
    main()
