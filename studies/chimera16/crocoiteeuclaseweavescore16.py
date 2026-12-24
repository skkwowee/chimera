"""First-kill incidence, conditional time and direct win forecast on the original grid."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("race", store)
    h = read("data", store)
    r = n["r"]
    i = np.arange(len(r))
    yes = h["yes"][i]
    early = h["dt"][i] <= 64
    tags = ["base", "now", "wrong", "fixed", "old", "moved", "sound", "other"]
    tests = [("now", tag) for tag in tags if tag != "now"] + [("sound", "other")]
    for k, _, new in forecasts(b, src):
        errors = {}
        timing = {}
        for tag in tags:
            first = q[k + tag + "first"]
            p = q[k + tag + "early"]
            win = q[k + tag + "win"]
            updated = (new + 0.5 * (win - q[k + "basewin"])).clip(0, 1)
            errors[tag] = (
                np.c_[first, first * p, win, updated] - np.c_[yes, yes & early, h["win"][i], h["win"][i]]
            ) ** 2
            timing[tag] = ((p - early) ** 2)[:, None]
        compare(rows, d, r, i >= 0, 0, "all", k[:-1], errors, tests, ["first", "early", "win", "blend"])
        compare(rows, d, r, yes, 0, "eligible", k[:-1], timing, tests, ["time"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
