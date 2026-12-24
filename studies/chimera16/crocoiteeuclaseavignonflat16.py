"""Isolate source, timing, movement, sightline, and cue-type evidence under fixed initialization."""

import numpy as np
from crocoiteeuclaseavignonnet16 import BASE, JOINT, cache, data, fit, folds, read, targets, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    y = targets(a)
    z = read("field", cache)
    out = {}
    for tag in ["flat", "gun", "step", "swap", "zero"]:
        cue = z["swap" if tag == "swap" else "signal"].copy().reshape(len(a["r"]), 6, 4)
        if tag == "gun":
            cue[:, 1::2] = 0
        if tag == "step":
            cue[:, ::2] = 0
        if tag == "zero":
            cue[:] = 0
        cue[:] = cue.max(2, keepdims=True)
        fields = BASE.split()
        base = []
        for name in fields:
            value = z[name]
            base.append(value)
        x = np.c_[np.concatenate(base, 1), cue.reshape(len(a["r"]), -1)]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = np.mean([fit(x, y, a["r"], tr, te, JOINT, seed, (100,))[100] for seed in (29, 190, 464)], 0)
        print(tag, flush=True)
    np.savez(cache("flat"), **out)


if __name__ == "__main__":
    main()
