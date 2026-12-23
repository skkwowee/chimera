"""Refit injury-race probabilities and specialist prices under fresh geometry."""

import numpy as np
from crocoiteeuclaselumencap16 import SPLITS, data, fit, store, train
from scipy.special import expit


def outcomes(v):
    with np.load(store("cap")) as f:
        y = f["y"]
    return np.c_[
        y, v["label"] == 3, v["targets"][:, :2], v["label"] == 2, v["label"] == 1, v["targets"][:, 2:], v["time"] <= 16
    ]


def main():
    b, _, v = data()
    out = {}
    y = outcomes(v)
    with np.load(store("cap")) as f:
        keep = f["keep"]
    with np.load(store("field")) as f:
        fields = dict(f)
    for name, x in fields.items():
        for split in SPLITS:
            tr, te = train(b, v, split)
            p = []
            for j, target in enumerate(y.T):
                w = fit(x, target, tr * keep if j < 2 else tr, 100)[te.argmax(0)]
                p.append(expit(w[:, 0] + (w[:, 1:] * x).sum(1)))
            out[split + "_" + name] = np.array(p).T
        print(name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
