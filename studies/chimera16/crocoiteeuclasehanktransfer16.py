"""Which contact features improve the immediate engagement and do their effects transfer?"""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    s = read("sharp", store)
    z = read("race", store)
    m = read("mass", store)
    for k, _, warp in forecasts(b, src):
        err = {}
        for tag in ["now", "sharp", "weak", "swap", "near", "all"]:
            base = f if tag == "now" else s
            fast = m[k + "nowfast"] if tag == "now" else s[k + tag + "fast"]
            if tag == "all":
                np.testing.assert_allclose(fast, z[k + "contactfast"], atol=1e-6)
            mass = base[k + tag + "mass"]
            direct = base[k + tag + "direct"]
            adjusted = (warp + 0.5 * (direct - f[k + "nowdirect"])).clip(0.001, 0.999)
            price = (f[k + "nowprice"] * mass).sum(1)
            integrated = (warp + 0.5 * (price - f[k + "nowdirect"])).clip(0.001, 0.999)
            err[tag] = np.c_[
                (fast - m["early"]) ** 2,
                ((mass - np.eye(3)[f["state"]]) ** 2).sum(1),
                (np.c_[direct, adjusted, integrated] - y[:, None]) ** 2,
            ]
        tests = [(tag, "now") for tag in err if tag != "now"] + [
            ("weak", "swap"),
            ("all", "sharp"),
            ("all", "near"),
            ("all", "weak"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], err, tests, ["fast", "state", "direct", "adjusted", "integrated"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehanktransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
