"""Apply shorter motion windows to incoming threat forecasts over all ten slots."""

import numpy as np
from crocoiteeuclasecantmodel16 import data, extra, flint, folds, predict, read, store
from crocoiteeuclaseflintrisk16 import joint, options, probes, relay, wane
from crocoiteeuclaselumenfield16 import rotate


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("slot", wane)
    x = options(s)["history"]
    i, v = s["i"], s["v"]
    p = read("probe", flint)
    alt = rotate(f["live"])
    kin = extra(read("history", store)["x"])
    raw = read("probe", store)
    r = read("ray", relay)
    out = {}
    for tag in ["one", "four", "trend", "brake", "fake"]:
        p["both"] = raw[tag if tag not in ("brake", "fake") else "one"]
        z = next(v for name, v in probes(p, s, r, n) if name == "both")
        if tag in ("brake", "fake"):
            z = np.c_[z, kin[i, v if tag == "brake" else alt[i, v]]]
        for k, tr, te in folds(b, src):
            prob = predict(np.c_[x, z], s["delay"] <= 128, tr[:, i], te[i], 300)
            pred = np.zeros_like(f["live"], float)
            pred[i, v] = prob
            out[k + tag] = pred
            out[k + tag + "law"] = joint(pred)
        print(tag)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()
