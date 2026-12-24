"""Keep the lateral model's parameter count and seed while adding forward-diagonal openings."""

import numpy as np
from crocoiteeuclasenimesnet16 import data, features, fit, folds, pairs, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    z = features(a)
    p = read("diagonal", store)
    line = p["line"]
    diag = np.c_[line.mean((1, 2)), (p["free"] & ~line).mean((1, 2))]
    e, rev, *_ = pairs(a)
    other = np.empty_like(a["i"])
    other[e], other[rev] = rev, e
    wide = np.c_[diag, diag[other]]
    out = {key: x for key, x in read("ablate", store).items() if key.endswith("base")}
    for tag, sweep in [("diagonal", wide), ("fan", (wide + z["corner"]) / 2)]:
        x = np.c_[z["state"], z["history"], z["motion"], sweep]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(a, x, tr, te, 29, [50])[50]
        print(tag, flush=True)
    np.savez(store("fan"), **out)


if __name__ == "__main__":
    main()
