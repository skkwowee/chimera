"""Separate equal round, read and player exposure in a shared survival model."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, folds, predict, read, store, wane
from crocoiteeuclasewanerisk16 import joint, options


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("slot", wane)
    i, v = s["i"], s["v"]
    r = n["r"][i]
    slots = r * 10 + v
    reads = np.bincount(n["r"])[r]
    live = count.sum(1)[i]
    out = {}
    for tag in ["move", "history", "wound"]:
        x = options(s)[tag]
        for k, tr, te in folds(b, src):
            m = tr[:, i]
            for name, w in [("round", balance(m, r)), ("player", balance(m, slots)), ("frame", m / (reads * live))]:
                if tag == "wound" and name != "round":
                    continue
                w = w * (m.sum(1) / w.sum(1))[:, None]
                prob = predict(x, s["delay"] <= 128, w, te[i], 300)
                p = np.zeros_like(f["live"], float)
                p[i, v] = prob
                out[k + name + tag] = p
                out[k + name + tag + "law"] = joint(p)
        print(tag)
    np.savez(store("slot"), **out)


if __name__ == "__main__":
    main()
