"""Move incidence and side separately into fixed round-win models; never observe the actual branch."""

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

    q = read("route", store)
    s = read("side", store)
    for k, _, warp in forecasts(b, src):
        for anchor in ["base", "now"]:
            price = f[k + anchor + "price"]
            direct = f[k + anchor + "direct"]
            mass = f[k + anchor + "mass"]
            side = mass[:, 1] / mass[:, 1:].sum(1).clip(1e-10)
            vals = {}
            for tag in ["orig", "feet", "nav", "joint", "focus", "wrong", "side", "roles", "duel", "full"]:
                updated = (
                    mass
                    if tag == "orig"
                    else q[k + (tag if tag in ["feet", "nav", "joint", "focus", "wrong"] else "focus") + "mass"]
                )
                t = side
                if tag in ["side", "full"]:
                    t = updated[:, 1] / updated[:, 1:].sum(1).clip(1e-10)
                if tag in ["roles", "duel"]:
                    t = s[k + tag + "side"]
                inc = 1 - (mass if tag == "side" else updated)[:, 0]
                pred = (np.c_[1 - inc, inc * t, inc * (1 - t)] * price).sum(1)
                new = (warp + 0.5 * (pred - direct)).clip(0.001, 0.999)
                vals[tag] = np.c_[(pred - y) ** 2, (new - y) ** 2, -y * np.log(new) - (1 - y) * np.log1p(-new)]
            vals["warp"] = np.c_[
                (direct - y) ** 2,
                (warp.clip(0.001, 0.999) - y) ** 2,
                -y * np.log(warp.clip(0.001, 0.999)) - (1 - y) * np.log1p(-warp.clip(0.001, 0.999)),
            ]
            tests = [(tag, "orig") for tag in vals if tag not in ["orig", "warp"]] + [
                (tag, "warp") for tag in vals if tag != "warp"
            ]
            compare(rows, d, r, r >= 0, 0, anchor, k[:-1], vals, tests, ["integrated", "win", "logloss"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplyprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
