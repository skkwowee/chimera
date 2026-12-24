"""Ask if looking down a possible approach lane helps predict the next qualifying death."""

import numpy as np
from crocoiteeuclasehankdistill16 import read, weave
from crocoiteeuclaseplyroute16 import designs
from crocoiteeuclaseplywall16 import store


def main():
    h = read("data", weave)
    z = read("features", weave)
    base = next(x for tag, x in designs(h, z) if tag == "focus")
    i, u = h["i"], h["u"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    a = read("aim", store)

    def peak(x):
        return np.maximum.reduceat(x, first, axis=0)

    def both(x):
        return np.c_[peak(x * (u < 5)[:, None]), peak(x * (u >= 5)[:, None])]

    hidden = a["blocked"]
    w = (a["route"] * hidden)[:, None]
    out = {}
    for tag in ["now", "old", "wrong", "candidate"]:
        out[tag] = np.c_[base, both(w * a[tag])]
    out["all"] = np.c_[base, both(a["route"][:, None] * a["now"])]
    out["shift"] = np.c_[base, both(w * (a["now"] - a["old"]).clip(0))]
    out["approach"] = np.c_[base, both(hidden[:, None] * a["now"] * (a["route"] - a["prior"]).clip(0)[:, None])]
    for tag in ["sound", "other"]:
        cues = z[tag][:, 2:4].astype(float)
        change = (a["now"] - a["old"]).clip(0).max(1)
        out[tag] = np.c_[out["now"], both(w * change[:, None] * cues)]
    np.savez(store("lane"), **out)


if __name__ == "__main__":
    main()
