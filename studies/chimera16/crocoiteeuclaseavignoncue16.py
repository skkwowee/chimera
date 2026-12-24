"""Screen cue and action associations on top of common event inputs, including the original cue bundle."""

import numpy as np
from crocoiteeuclaseavignonnet16 import BASE, JOINT, cache, data, fit, folds, read, targets, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    y = targets(a)
    z = read("field", cache)
    s = read("react", cache)
    base = np.concatenate([z[name] for name in (BASE + " signal").split()] + [s["base"]], 1)
    out = {}
    for tag in ["true", "zero", "swap", "peer", "earlier", "late", "gun", "step"]:
        choice = tag if tag not in ["zero", "gun", "step"] else "true"
        x = np.c_[
            base,
            s[choice + "gun"] * int(tag not in ["step", "zero"]),
            s[choice + "step"] * int(tag not in ["gun", "zero"]),
        ]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(x, y, a["r"], tr, te, JOINT, 29, (100,))[100]
        print(tag, flush=True)
    np.savez(cache("cue"), **out)


if __name__ == "__main__":
    main()
