"""Separate weighted pair context from contact incidence and final round pricing."""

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

    p = read("side", store)
    q = read("route", store)
    target = np.eye(3)[f["state"]]
    yes = f["state"] > 0
    for k, _, warp in forecasts(b, src):
        inc = 1 - q[k + "focusmass"][:, 0]
        orig = f[k + "nowmass"][:, 1] / (1 - f[k + "nowmass"][:, 0]).clip(1e-9)
        price = f[k + "nowprice"]
        direct = f[k + "nowdirect"]
        vals = {}
        cond = {}
        for tag in [
            "base",
            "duel",
            "other",
            "help",
            "flat",
            "aim",
            "now",
            "wrong",
            "stale",
            "soundcue",
            "othercue",
            "roles",
            "placebo",
        ]:
            t = orig if tag == "base" else p[k + tag + "side"]
            pred = direct if tag == "base" else p[k + tag + "direct"]
            mass = np.c_[1 - inc, inc * t, inc * (1 - t)]
            cond[tag] = (t[yes] - target[yes, 1])[:, None] ** 2
            val = (price * mass).sum(1)
            update = (warp + 0.5 * (pred - direct)).clip(0.001, 0.999)
            combo = (warp + 0.5 * (val - direct)).clip(0.001, 0.999)
            vals[tag] = np.c_[((mass - target) ** 2).sum(1), (np.c_[pred, val, update, combo] - y[:, None]) ** 2]
        tests = [(name, "base") for name in vals if name != "base"] + [
            ("duel", "other"),
            ("now", "wrong"),
            ("now", "stale"),
            ("help", "flat"),
            ("soundcue", "othercue"),
            ("roles", "placebo"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], vals, tests, ["state", "direct", "price", "adjust", "combo"])
        compare(rows, d, r[yes], yes[yes], 0, "eligible", k[:-1], cond, tests, ["side"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplyeffect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
