"""Keep the participant network's width and seed fixed for geometry and movement tests."""

import numpy as np
from crocoiteeuclasenimesnet16 import data, features, fit, folds, pairs, path, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    z = features(a)
    p = read("peek", path)
    e, rev, *_ = pairs(a)
    reverse = np.empty_like(a["i"])
    reverse[e], reverse[rev] = rev, e
    free = p["free"].mean((1, 2))
    span = np.c_[free, np.zeros_like(free)]
    width = np.c_[span, span[reverse]]
    corner = z["corner"]
    out = {}
    for tag, history, motion, sweep in [
        ("base", "history", "motion", corner),
        ("open", "history", "motion", corner * [1, 0, 1, 0]),
        ("hide", "history", "motion", corner * [0, 1, 0, 1]),
        ("free", "history", "motion", width),
        ("still", "history", None, corner),
        ("lag", "history", "lag", corner),
        ("wrong", "history", "wrong", corner),
        ("state", None, "motion", corner),
    ]:
        hist = z[history] if history else np.zeros_like(z["history"])
        move = z[motion] if motion else np.zeros_like(z["motion"])
        x = np.c_[z["state"], hist, move, sweep]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(a, x, tr, te, 29, [50])[50]
        print(tag, flush=True)
    np.savez(store("ablate"), **out)


if __name__ == "__main__":
    main()
