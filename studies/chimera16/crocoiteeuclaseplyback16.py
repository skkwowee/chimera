"""Conditional diagnostic and prospective all-pairs integration for a return or shooter death."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclaseplywall16 import store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", filament)
    rows = []

    s = read("survive", store)
    q = read("route", store)
    p = read("pair", filament)
    i, u, v = p["i"], p["u"], p["v"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    event = s["eligible"]
    win = event[i] & (u == f["a"][i]) & (v == f["v"][i])
    np.testing.assert_array_equal(i[win], np.flatnonzero(event))
    target = np.c_[s["dead"], s["reply"]]
    for k, _, _ in forecasts(b, src):
        mass = q[k + "focusmass"]
        prob = p[k + "now"] * mass[i, 1 + (u >= 5).astype(int)]
        vals = {}
        cond = {}
        for tag in ["base", "nav", "help", "wrong", "all"]:
            forecasts0 = np.c_[s[k + tag + "lost"], s[k + tag + "return"]]
            cond[tag] = (forecasts0[win] - target[event]) ** 2
            vals[tag] = (np.add.reduceat(prob[:, None] * forecasts0, first, axis=0) - target) ** 2
        tests = [("nav", "base"), ("help", "base"), ("help", "wrong"), ("all", "help"), ("all", "base")]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], vals, tests, ["lost", "return"])
        compare(rows, d, r[event], event[event], 0, "conditional", k[:-1], cond, tests, ["lost", "return"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplyback.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
