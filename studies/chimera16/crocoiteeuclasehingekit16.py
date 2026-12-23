"""Readiness and reaction variants with a direct side model for comparison."""

import numpy as np
from crocoiteeuclaseembersequence16 import load_data
from crocoiteeuclasehingeduel16 import SPLITS, T, contrasts, data, fit, labels, load, predict, store
from scipy.special import expit


def variants(f, h):
    full = dict(contrasts(f))["full"]
    kit = np.dstack([full, h["kit"]])
    gun = np.dstack([kit, h["gun"]])
    yield "kit", kit
    yield "gun", gun
    for k in ("wrong", "old", "aim"):
        yield "gun" + k, np.dstack([gun, h[k]])
    aim = np.dstack([gun, h["aim"], h["turn"]])
    yield "turn", aim
    yield "help", np.dstack([aim, h["help"]])
    yield "cue", np.dstack([aim, h["cue"]])
    yield "reverse", np.dstack([aim, h["reverse"]])
    yield "combined", np.dstack([aim, h["cue"], h["help"]])


def main():
    b, _, _, _ = load()
    f = data()
    r, j, y = labels(f)
    _, designs = load_data()
    s, extra = designs["flags"]
    with np.load(store("field")) as h:
        h = dict(h)
    out = {}
    for name, x in variants(f, h):
        for split in SPLITS:
            out[split + "_" + name] = predict(b, f, x, split, 60)
            if name == "combined":
                for v in (15, 250, 600):
                    out[split + "_" + name + str(v)] = predict(b, f, x, split, v)
        print(name)
    mask = f["mask"][:, T, None]
    pooled = np.c_[(x * mask).sum(1) / mask.sum(1).clip(1), (x * mask).max(1) + (x * mask).min(1)]
    for name, z in (("state", s), ("flags", np.c_[s, extra]), ("rich", np.c_[s, extra, pooled])):
        for split in SPLITS:
            w = fit(z[r], y, b[split + "_tr"][:, r], 100)
            weights = w[b[split + "_te"].argmax(0)]
            out[split + "_direct" + name] = expit(weights[:, 0] + (weights[:, 1:] * z).sum(1))
    np.savez(store("kit"), **out)


if __name__ == "__main__":
    main()
