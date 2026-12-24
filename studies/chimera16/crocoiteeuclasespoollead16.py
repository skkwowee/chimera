"""Train explicitly for replies still at least a quarter or half second away."""

import numpy as np
from crocoiteeuclasespooltrade16 import data, folds, options, predict, read, store


def main():
    b, *_ = data()
    o = read("data", store)
    f = read("field", store)
    i = f["i"]
    r = o["r"][i]
    delay = o["reply"][i] - o["lag"][i]
    x = dict(options(o, f))
    out = {}
    for tag in ["now", "old", "damage", "change", "cues"]:
        for k, tr, te in folds(b, o["src"][i]):
            for threshold in [16, 32]:
                y = f["reply"] & (delay >= threshold)
                out[k + tag + str(threshold)] = predict(x[tag], y, r, tr, te, r >= 0, 5)
        print(tag, flush=True)
    np.savez(store("lead"), **out)


if __name__ == "__main__":
    main()
