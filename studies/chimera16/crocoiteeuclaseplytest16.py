"""Separate incidence and conversion: score conditional side only among qualifying cases."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclasehankdistill16 import store as hank
from crocoiteeuclaseplywall16 import store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    s = read("bridge", hank)
    z = read("route", store)
    m = read("mass", hank)
    state = f["state"]
    yes = state > 0
    target = np.eye(3)[state]
    for k, _, warp in forecasts(b, src):
        vals = {}
        cond = {}
        for tag in ["now", "range", "joint", "feet", "nav", "side", "blind", "quality", "closing", "focus", "wrong"]:
            src0 = f if tag == "now" else s if tag in ["range"] else z
            mass = src0[k + tag + "mass"]
            fast = m[k + "nowfast"] if tag == "now" else src0[k + tag + "fast"]
            inc = mass[:, 1:].sum(1)
            side = mass[:, 1] / inc.clip(1e-12)
            ref = f[k + "nowmass"]
            old = 1 - ref[:, 0]
            t = ref[:, 1] / old.clip(1e-12)
            time = np.c_[1 - inc, inc * t, inc * (1 - t)]
            role = np.c_[1 - old, old * side, old * (1 - side)]

            def loss(q, target=target):
                return ((q - target) ** 2).sum(1)

            direct = src0[k + tag + "direct"]
            adj = (warp + 0.5 * (direct - f[k + "nowdirect"])).clip(0.001, 0.999)
            vals[tag] = np.c_[
                (fast - m["early"]) ** 2,
                (inc - yes) ** 2,
                loss(mass),
                loss(time),
                loss(role),
                (direct - y) ** 2,
                (adj - y) ** 2,
            ]
            cond[tag] = (side[yes] - (state[yes] == 1))[:, None] ** 2
        tests = [(tag, "now") for tag in vals if tag != "now"] + [
            (tag, "range") for tag in vals if tag not in ["range", "now"]
        ]
        tests.extend([("nav", "feet"), ("joint", "feet"), ("focus", "wrong"), ("side", "joint"), ("closing", "joint")])
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "all",
            k[:-1],
            vals,
            tests,
            ["fast", "incidence", "state", "timing", "direction", "direct", "adjusted"],
        )
        compare(rows, d, r[yes], yes[yes], 0, "observed", k[:-1], cond, tests, ["side"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplytest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
