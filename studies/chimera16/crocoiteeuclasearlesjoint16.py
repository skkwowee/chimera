"""Test simultaneous sweeps against single-player sweeps and free space."""

import numpy as np
from crocoiteeuclasearlesfit16 import design, fit, folds, pairs, path, read, store
from crocoiteeuclaseoxfordpool16 import sat


def main():
    b, a, z, wide = design()
    e, rev, *_ = pairs(a)
    back = np.empty_like(a["i"])
    back[e], back[rev] = rev, e
    line = read("double", path)["line"]
    free = read("diagonal", store)["free"]
    possible = free[:, :, :, None] & free[back, :, None, :]
    assert (possible | ~line).all()

    def summarize(arr):
        return np.c_[arr[:, :2].mean((1, 2, 3)), arr[:, 2].mean((1, 2)), arr.any((1, 2, 3)), arr.all((2, 3)).any(1)]

    both = summarize(line)
    span = summarize(possible)
    other = read("field", sat)["other"]
    out = {}
    for tag, info in [
        ("zero", np.zeros_like(both)),
        ("both", both),
        ("space", span),
        ("other", both[other]),
        ("mixed", np.c_[both[:, :2], span[:, :2]]),
    ]:
        x = np.c_[z["state"], z["history"], z["motion"], wide, info]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(a, x, tr, te, 29, [50])[50]
        print(tag, flush=True)
    np.savez(path("joint"), **out)


if __name__ == "__main__":
    main()
