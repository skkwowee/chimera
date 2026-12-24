"""Distinguish side prediction and round improvement from global team composition."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclaseplywall16 import store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    trait = read("traits", store)
    support = read("side", store)
    q = read("route", store)
    yes = f["state"] > 0
    for k, _, warp in forecasts(b, src):
        mass = q[k + "focusmass"]
        inc = 1 - mass[:, 0]
        price = f[k + "baseprice"]
        direct = f[k + "basedirect"]
        old = f[k + "nowmass"]
        options = {
            name: trait[k + name]
            for name in ["uniform", "center", "health", "equipment", "stance", "speed", "hpgear", "residual"]
        }
        for name in ["duel", "other", "roles"]:
            options[name] = support[k + name + "side"]
        options["baseline"] = old[:, 1] / (1 - old[:, 0]).clip(1e-10)
        cond = {}
        values = {}
        for name, side in options.items():
            cond[name] = (side[yes] - (f["state"][yes] == 1))[:, None] ** 2
            v = (np.c_[1 - inc, inc * side, inc * (1 - side)] * price).sum(1)
            new = (warp + 0.5 * (v - direct)).clip(0.001, 0.999)
            values[name] = np.c_[(v - y) ** 2, (new - y) ** 2, -y * np.log(new) - (1 - y) * np.log1p(-new)]
        tests = [(name, "baseline") for name in options if name != "baseline"] + [
            ("duel", "other"),
            ("duel", "uniform"),
            ("center", "uniform"),
            ("duel", "health"),
            ("duel", "stance"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], values, tests, ["integrated", "win", "logloss"])
        compare(rows, d, r[yes], yes[yes], 0, "observed", k[:-1], cond, tests, ["side"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplywins.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
