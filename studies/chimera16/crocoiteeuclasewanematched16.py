"""Match win training support and expose a direct model to pooled slot features."""

import numpy as np
from crocoiteeuclasewanelaw16 import data, designs, enhance, folds, predict, read, relay, store


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("slot", store)
    x = np.c_[s["move"][:, 1], s["sight"], s["loss"], s["history"]]
    slot = np.zeros((*f["live"].shape, x.shape[1]))
    slot[s["i"], s["v"]] = x
    pooled = slot.reshape(len(route), 2, 5, -1).max(2).reshape(len(route), -1)
    cue = dict(designs(read("pair", relay), n, f))["cue"]
    rich = np.c_[cue, enhance(n, f), route[:, -8:]]
    y = b["win"][src]
    sizes = np.bincount(n["r"])[n["r"]]
    out = {}
    for tag, x, pen in [
        ("route", route, 100),
        ("rich", rich, 100),
        ("slot", np.c_[route, pooled], 100),
        ("shrink", np.c_[route, pooled], 500),
        ("balanced", route, 100),
    ]:
        for k, tr, te in folds(b, src):
            if tag == "balanced":
                w = tr / sizes
                tr = w * (tr.sum(1) / w.sum(1))[:, None]
            out[k + tag] = predict(x, y, tr, te, pen)
        print(tag)
    np.savez(store("matched"), **out)


if __name__ == "__main__":
    main()
